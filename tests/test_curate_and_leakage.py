"""Unit & live integrity tests for curation, `[D1]`/`[D2]` canonicalization, and zero-leakage splits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from toolforge.config import PROCESSED_DATA_DIR, SCHEMAS_PATH
from toolforge.data.canonicalize import (
    build_tool_rename_map,
    canonicalize_parameters,
    canonicalize_sample_tools_and_calls,
    canonicalize_tool_definition,
    canonicalize_tool_name,
    enforce_closed_object_schemas,
    validate_calls_against_tools,
)
from toolforge.data.curate import (
    count_chatml_tokens,
    curate_datasets,
    load_curation_tokenizer,
    normalize_candidate,
    write_jsonl_atomic,
)
from toolforge.data.curate import main as curate_main
from toolforge.data.dedup_and_split import (
    classify_slice,
    compute_sample_sha256,
    compute_template_fingerprint,
    deduplicate_samples,
    stratified_cluster_disjoint_split,
)
from toolforge.data.leakage import (
    assert_zero_leakage,
    audit_split_leakage,
    load_jsonl_samples,
)
from toolforge.data.leakage import main as leakage_main
from toolforge.data.parsers import (
    RawCandidate,
    is_english_text,
    parse_glaive_row,
    parse_hermes_row,
    parse_pythonic_calls,
    parse_toolace_row,
    parse_xlam_irrelevance_row,
    rewrite_pythonic_call_identifiers,
)


def test_toolace_d1_ast_identifier_rewrite_and_literal_safety() -> None:
    """Verify `[D1]` rewrites space/slash/dot tool names outside strings and blocks non-literals."""
    rename_map = {
        "Market Trends API": "Market_Trends_API",
        "Market Trends": "Market_Trends",
        "finance/v1:get.quote": "finance_v1_get_quote",
    }
    raw_call_str = (
        '[Market Trends API(query="Check Market Trends API(x=1) now", limit=5), '
        "finance/v1:get.quote(ticker='NVDA', note='''Keep Market Trends(y=2) literal''')]"
    )
    rewritten = rewrite_pythonic_call_identifiers(raw_call_str, rename_map)
    assert rewritten.startswith("[Market_Trends_API(")
    assert '"Check Market Trends API(x=1) now"' in rewritten
    assert "'''Keep Market Trends(y=2) literal'''" in rewritten

    parsed = parse_pythonic_calls(raw_call_str, rename_map)
    assert parsed == [
        {
            "name": "Market_Trends_API",
            "arguments": {"query": "Check Market Trends API(x=1) now", "limit": 5},
        },
        {
            "name": "finance_v1_get_quote",
            "arguments": {"ticker": "NVDA", "note": "Keep Market Trends(y=2) literal"},
        },
    ]

    # JSON-style true/false/null identifiers inside Pythonic calls are mapped cleanly
    bool_null_calls = parse_pythonic_calls(
        '[Market Trends API(active=true, archived=false, cursor=null, tags=["a", "b"])]',
        rename_map,
    )
    assert bool_null_calls == [
        {
            "name": "Market_Trends_API",
            "arguments": {
                "active": True,
                "archived": False,
                "cursor": None,
                "tags": ["a", "b"],
            },
        }
    ]

    # Reject RCE, positional args, **kwargs unpacking, unknown names, and >16 calls
    assert parse_pythonic_calls("[__import__('os').system('id')]", rename_map) is None
    assert parse_pythonic_calls("[eval('1+1')]", rename_map) is None
    assert parse_pythonic_calls("[Market Trends API('positional')]", rename_map) is None
    assert parse_pythonic_calls("[Market Trends API(**{'a': 1})]", rename_map) is None
    assert parse_pythonic_calls("[Unknown_Tool(a=1)]", rename_map) is None

    # End-to-end parse_toolace_row
    toolace_row = {
        "id": "ta_42",
        "system": (
            'Here is a list of functions: [{"name": "Market Trends API", '
            '"description": "Search market trends.", '
            '"parameters": {"type": "dict", "properties": {"sector": {"type": "str"}}, '
            '"required": ["sector"]}}]'
        ),
        "conversations": [
            {"from": "user", "value": "Show semiconductor market trends."},
            {"from": "assistant", "value": '[Market Trends API(sector="semiconductors")]'},
        ],
    }
    cand = parse_toolace_row(toolace_row, 0)
    assert cand is not None
    assert cand.source_dataset == "Team-ACE/ToolACE"
    assert cand.source_row_id == "ta_42"
    assert cand.tools[0]["name"] == "Market_Trends_API"
    assert cand.expected_calls == [
        {"name": "Market_Trends_API", "arguments": {"sector": "semiconductors"}}
    ]

    # ToolACE empty `[]` abstentions are discarded per §2.1
    abstention_row = {
        **toolace_row,
        "conversations": [
            {"from": "user", "value": "Write a poem."},
            {"from": "assistant", "value": "[]"},
        ],
    }
    assert parse_toolace_row(abstention_row, 1) is None


def test_toolace_d1_hyphen_in_tool_name_ast_rewrite() -> None:
    """Verify `[D1]` hyphen-in-name ToolACE calls (`finance/v1:get-quote`) parse cleanly via AST."""
    raw_tools = [
        {
            "name": "finance/v1:get-quote",
            "description": "Fetch live equity quote.",
            "parameters": {
                "type": "dict",
                "properties": {"ticker": {"type": "str"}},
                "required": ["ticker"],
            },
        }
    ]
    rename_map = build_tool_rename_map(raw_tools)
    assert rename_map == {"finance/v1:get-quote": "finance_v1_get-quote"}

    parsed = parse_pythonic_calls("[finance/v1:get-quote(ticker='NVDA')]", rename_map)
    assert parsed == [{"name": "finance_v1_get-quote", "arguments": {"ticker": "NVDA"}}]


def test_glaive_v2_double_json_unwrap_and_clean_abstention() -> None:
    """Verify `parse_glaive_row` unwraps double-JSON prior to `FUNCTION RESPONSE:` and filters abstentions."""
    glaive_tool_json = json.dumps(
        [
            {
                "name": "get_stock_price",
                "description": "Get latest stock price.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
            {
                "name": "get_fx_rate",
                "description": "Get FX rate.",
                "parameters": {
                    "type": "object",
                    "properties": {"pair": {"type": "string"}},
                    "required": ["pair"],
                },
            },
            {
                "name": "calc_mortgage",
                "description": "Calculate monthly payment.",
                "parameters": {
                    "type": "object",
                    "properties": {"principal": {"type": "number"}},
                    "required": ["principal"],
                },
            },
        ]
    )
    system_prompt = f"You are a helpful assistant. Use them if required - {glaive_tool_json}"

    # 1. Double-encoded arguments string + trailing FUNCTION RESPONSE multi-turn continuation
    call_chat = (
        "USER: Check NVDA stock price please.\n"
        'ASSISTANT: <functioncall> {"name": "get_stock_price", "arguments": "{\\"ticker\\": \\"NVDA\\"}"} <|endoftext|>\n'
        'FUNCTION RESPONSE: {"price": 138.5}\n'
        "ASSISTANT: NVDA is trading at $138.50."
    )
    parsed_call = parse_glaive_row({"system": system_prompt, "chat": call_chat}, 7)
    assert parsed_call is not None
    assert parsed_call.source_row_id == "glaive_7"
    assert parsed_call.expected_calls == [
        {"name": "get_stock_price", "arguments": {"ticker": "NVDA"}}
    ]

    # 2. Clean abstention across >=3 tools without mentioning any tool name
    abs_chat = (
        "USER: How do I caramelize onions evenly?\n"
        "ASSISTANT: Cook sliced onions slowly over medium-low heat with butter and salt. <|endoftext|>"
    )
    parsed_abs = parse_glaive_row({"system": system_prompt, "chat": abs_chat}, 8)
    assert parsed_abs is not None
    assert parsed_abs.expected_calls == []

    # 3. Abstention mentioning a candidate tool name is rejected to avoid noisy labels
    noisy_abs_chat = (
        "USER: Can you check my portfolio?\n"
        "ASSISTANT: I only have get_stock_price and cannot view your personal portfolio. <|endoftext|>"
    )
    assert parse_glaive_row({"system": system_prompt, "chat": noisy_abs_chat}, 9) is None


def test_xlam_d2_boolean_required_pop_and_type_mappings() -> None:
    """Verify `[D2]` pops per-parameter boolean `'required'` and maps Python types to Draft 2020-12."""
    raw_xlam_params = {
        "ticker": {"type": "str", "description": "Ticker symbol", "required": True},
        "limit": {"type": "int", "default": 10, "required": False},
        "ratio": {"type": "float", "required": "true"},
        "adjusted": {"type": "bool", "required": False},
        "tags": {"type": "list[str]", "required": False},
        "filters": {
            "type": "dict",
            "properties": {
                "exchange": {"type": "str", "required": True},
                "include_otc": {"type": "bool", "required": False},
            },
            "required": False,
        },
    }
    canon = canonicalize_parameters(raw_xlam_params)
    Draft202012Validator.check_schema(canon)

    assert canon["type"] == "object"
    assert canon["additionalProperties"] is False
    assert canon["required"] == ["ratio", "ticker"]
    assert canon["properties"]["ticker"]["type"] == "string"
    assert canon["properties"]["limit"]["type"] == "integer"
    assert canon["properties"]["ratio"]["type"] == "number"
    assert canon["properties"]["adjusted"]["type"] == "boolean"
    assert canon["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}
    assert canon["properties"]["filters"]["type"] == "object"
    assert canon["properties"]["filters"]["required"] == ["exchange"]

    # Ensure zero per-property boolean "required" keys survive anywhere
    for prop_schema in canon["properties"].values():
        if prop_schema.get("type") != "object":
            assert "required" not in prop_schema

    # End-to-end parse_xlam_irrelevance_row
    xlam_tools = [
        {
            "name": f"finance_tool_{i}",
            "description": f"Finance distractor tool {i}.",
            "parameters": {
                "symbol": {"type": "str", "description": "Asset symbol", "required": True},
                "window": {"type": "int", "default": 5, "required": False},
            },
        }
        for i in range(4)
    ]
    xlam_cand = parse_xlam_irrelevance_row(
        {
            "id": "xlam_99",
            "query": "What temperature should water be for blooming active dry yeast?",
            "tools": json.dumps(xlam_tools),
            "answers": "[]",
        },
        99,
    )
    assert xlam_cand is not None
    assert xlam_cand.source_dataset == "MadeAgents/xlam-irrelevance-7.5k"
    assert xlam_cand.expected_calls == []
    assert len(xlam_cand.tools) == 4
    for td in xlam_cand.tools:
        Draft202012Validator.check_schema(td["parameters"])

    # Canonicalizer edge checks: tool name collisions, closed schemas, call validation
    assert canonicalize_tool_name("123-api/run") == "fn_123-api_run"
    assert canonicalize_tool_name("___") == "fn_tool"
    assert (
        build_tool_rename_map([{"name": "foo.bar"}, {"name": "foo_bar"}]) is None
    )  # collision
    assert build_tool_rename_map([]) is None
    assert build_tool_rename_map(["not_a_dict"]) is None  # type: ignore[list-item]
    assert canonicalize_tool_definition({"name": "", "parameters": {}}) is None
    wrapped_td = canonicalize_tool_definition(
        {
            "type": "function",
            "function": {
                "name": "wrapped_fn",
                "description": "",
                "arguments": '{"q": "str, optional"}',
            },
        }
    )
    assert wrapped_td is not None
    assert wrapped_td["description"] == "Invoke tool wrapped_fn."
    assert wrapped_td["parameters"]["required"] == []

    # Rich schema canonicalization branches: unions, lists, items, combinators, bounds, bad regex
    rich_schema = canonicalize_parameters(
        {
            "properties": {
                "opt_union": {"type": "str | int | None", "title": "Union Field"},
                "list_type": {"type": ["string", "null"], "minLength": 1, "maxLength": 20},
                "multi_list_type": {"type": ["string", "integer"]},
                "only_null": {"type": ["null"]},
                "opt_wrap": {"type": "Optional[float]", "minimum": 0.0, "maximum": 100.0, "multipleOf": 0},
                "pos_mult": {"type": "number", "multipleOf": 0.5, "exclusiveMinimum": 0, "exclusiveMaximum": 10},
                "tuple_items": {"type": "array", "items": ["str", "int"], "minItems": 1, "maxItems": 4, "uniqueItems": True},
                "single_item_list": {"type": "array", "items": [{"type": "str"}]},
                "bool_items": {"type": "array", "items": False, "prefixItems": [{"type": "str"}]},
                "regex_ok": {"type": "str", "pattern": "^[A-Z]+$", "format": "hostname", "const": "ABC"},
                "regex_bad": {"type": "str", "pattern": "[unclosed", "enum": ["a", "a", float("nan")]},
                "comb": {"anyOf": [{"type": "str"}, {"type": "int"}], "default": ("x", "y")},
                "open_obj": {
                    "type": "object",
                    "properties": {"k": "str"},
                    "additionalProperties": True,
                    "required": ["k", "extra_req"],
                },
            }
        }
    )
    Draft202012Validator.check_schema(rich_schema)
    assert rich_schema["properties"]["opt_union"]["type"] == ["string", "integer"]
    assert rich_schema["properties"]["list_type"]["type"] == ["string", "null"]
    assert "list_type" not in rich_schema["required"]
    assert "pattern" not in rich_schema["properties"]["regex_bad"]
    assert rich_schema["properties"]["regex_bad"]["enum"] == ["a"]
    assert "multipleOf" not in rich_schema["properties"]["opt_wrap"]
    assert rich_schema["properties"]["pos_mult"]["multipleOf"] == 0.5
    assert rich_schema["properties"]["open_obj"]["additionalProperties"] is True
    assert "extra_req" in rich_schema["properties"]["open_obj"]["required"]

    assert canonicalize_parameters("")["properties"] == {}
    assert canonicalize_parameters("{malformed")["properties"] == {}

    closed = enforce_closed_object_schemas(
        {
            "type": "object",
            "properties": {"nested": {"type": "object", "properties": {}}},
            "items": {"type": "object", "properties": {}},
            "prefixItems": [{"type": "object", "properties": {}}],
            "anyOf": [{"type": "object", "properties": {}}],
        }
    )
    assert closed["additionalProperties"] is False
    assert closed["properties"]["nested"]["additionalProperties"] is False

    # Call validation error branches
    ok_valid, errs = validate_calls_against_tools(
        [{"name": "finance_tool_0", "arguments": {"symbol": "AAPL"}}],
        xlam_cand.tools,
    )
    assert ok_valid is True and errs == []
    assert not validate_calls_against_tools([{}] * 17, xlam_cand.tools)[0]
    assert not validate_calls_against_tools([], [])[0]
    bad_ok, bad_errs = validate_calls_against_tools(
        [
            {"only_name": "x"},
            {"name": "", "arguments": {}},
            {"name": "finance_tool_0", "arguments": "not_dict"},  # type: ignore[dict-item]
            {"name": "finance_tool_0", "arguments": {"symbol": float("nan")}},
            {"name": "unknown_tool", "arguments": {}},
            {"name": "finance_tool_0", "arguments": {"symbol": 123}},
        ],
        xlam_cand.tools,
    )
    assert bad_ok is False and len(bad_errs) == 6
    assert canonicalize_sample_tools_and_calls(xlam_cand.tools, [{"name": "missing", "arguments": {}}]) is None


def test_parse_hermes_row_xml_tool_call_and_abstention() -> None:
    """Verify `parse_hermes_row` parses `<tools>` + `<tool_call>` XML blocks and clean abstentions."""
    tools_list = [
        {
            "name": f"tool_{i}",
            "description": f"Tool {i}",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        }
        for i in range(3)
    ]
    hermes_call_row = {
        "conversations": [
            {"from": "system", "value": f"Available tools:\n<tools>{json.dumps(tools_list)}</tools>"},
            {"from": "human", "value": "Run tool_0 on query alpha."},
            {
                "from": "gpt",
                "value": '<tool_call>{"name": "tool_0", "arguments": {"q": "alpha"}}</tool_call>',
            },
        ]
    }
    cand = parse_hermes_row(hermes_call_row, 1)
    assert cand is not None
    assert cand.source_dataset == "NousResearch/hermes-function-calling-v1"
    assert cand.expected_calls == [{"name": "tool_0", "arguments": {"q": "alpha"}}]

    hermes_abs_row = {
        "conversations": [
            {"from": "system", "value": f"<tools>{json.dumps(tools_list)}</tools>"},
            {"from": "human", "value": "Explain photosynthesis in two sentences."},
            {"from": "gpt", "value": "Plants convert sunlight, water, and CO2 into glucose and oxygen."},
        ]
    }
    abs_cand = parse_hermes_row(hermes_abs_row, 2)
    assert abs_cand is not None
    assert abs_cand.expected_calls == []

    # Parser defensive & rejection branches across English filter, ToolACE, Glaive, xLAM, and Hermes
    assert is_english_text(None) is False  # type: ignore[arg-type]
    assert is_english_text("   \n\t ") is False
    assert is_english_text("请帮我查询今天北京的天气情况") is False
    assert is_english_text("Check NVDA’s €120 price target — today!") is True

    assert rewrite_pythonic_call_identifiers("", {}) == ""
    assert (
        rewrite_pythonic_call_identifiers(
            'prefix_Market Trends API(a="escaped \\" quote")',
            {"Market Trends API": "Market_Trends_API"},
        )
        == 'prefix_Market Trends API(a="escaped \\" quote")'
    )
    assert parse_pythonic_calls(123, {"a": "a"}) is None  # type: ignore[arg-type]
    assert parse_pythonic_calls("not_bracketed", {"a": "a"}) is None
    assert parse_pythonic_calls("[a(x=1, x=2)]", {"a": "a"}) is None
    assert parse_pythonic_calls("[a(d={1: 'bad_key'})]", {"a": "a"}) is None
    assert parse_pythonic_calls("[a(v=1.5, tup=(1, 2), d={'k': 'v'})]", {"a": "a"}) == [
        {"name": "a", "arguments": {"v": 1.5, "tup": [1, 2], "d": {"k": "v"}}}
    ]

    # ToolACE explicit tools JSON string & rejection cases
    assert parse_toolace_row("not_dict", 0) is None  # type: ignore[arg-type]
    assert parse_toolace_row({"system": "请查询", "conversations": []}, 0) is None
    ta_explicit = parse_toolace_row(
        {
            "tools": json.dumps(tools_list[:1]),
            "conversations": [
                {"from": "human", "value": "Search alpha."},
                {"from": "gpt", "value": '[tool_0(q="alpha")]'},
            ],
        },
        3,
    )
    assert ta_explicit is not None and ta_explicit.source_row_id == "toolace_3"

    # Glaive single-quoted Python-literal fallback & rejection cases
    glaive_sys = f"Use them if required - {json.dumps(tools_list)}"
    glaive_sq = parse_glaive_row(
        {
            "system": glaive_sys,
            "chat": "USER: Run alpha.\nASSISTANT: <functioncall> '{'name': 'tool_0', 'arguments': {'q': 'alpha'}}' <|endoftext|>",
        },
        10,
    )
    assert glaive_sq is not None and glaive_sq.expected_calls[0]["arguments"] == {"q": "alpha"}
    assert parse_glaive_row({"system": "No marker", "chat": "USER: hi\nASSISTANT: ok"}, 11) is None
    assert parse_glaive_row({"system": glaive_sys, "chat": "USER: a USER: b\nASSISTANT: ok"}, 12) is None

    # xLAM rejection branches
    assert parse_xlam_irrelevance_row({"query": "hi", "tools": "{bad", "answers": "[]"}, 0) is None
    assert parse_xlam_irrelevance_row({"query": "hi", "tools": tools_list, "answers": '[{"name":"tool_0"}]'}, 0) is None

    # Hermes explicit tools string, stringified arguments, and malformed XML rejection
    hermes_str_args = parse_hermes_row(
        {
            "id": "h_str",
            "tools": json.dumps(tools_list),
            "conversations": [
                {"from": "user", "value": "Run beta."},
                {
                    "from": "assistant",
                    "value": '<tool_call>{"name": "tool_0", "arguments": "{\\"q\\": \\"beta\\"}"}</tool_call>',
                },
            ],
        },
        4,
    )
    assert hermes_str_args is not None and hermes_str_args.source_row_id == "h_str"
    assert (
        parse_hermes_row(
            {
                "tools": tools_list,
                "conversations": [
                    {"from": "user", "value": "Run beta."},
                    {"from": "assistant", "value": "<tool_call>{bad_json}</tool_call>"},
                ],
            },
            5,
        )
        is None
    )


def test_dedup_cluster_disjoint_split_leakage_auditor_and_curate_helpers(
    tmp_path: Path,
) -> None:
    """Verify deduplication, cross-slice fingerprint lock, leakage auditor, and `curate_datasets`."""
    candidates: list[RawCandidate] = []

    # Build a synthetic pool across all 4 slices, including a cross-slice fingerprint collision trap!
    for i in range(12):
        t_single = [
            {
                "name": f"single_fn_{i}",
                "description": "Single tool",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                },
            }
        ]
        candidates.append(
            RawCandidate(
                source_dataset="glaiveai/glaive-function-calling-v2",
                source_row_id=f"s_{i}",
                user_query=f"Process distinct single workflow alpha_{i} for 'client'.",
                tools=t_single,
                expected_calls=[{"name": f"single_fn_{i}", "arguments": {"item": "client"}}],
            )
        )
        # Exact duplicate candidate with different row_id -> must be deduplicated
        if i == 0:
            candidates.append(
                RawCandidate(
                    source_dataset="glaiveai/glaive-function-calling-v2",
                    source_row_id="s_0_dup",
                    user_query="Process distinct single workflow alpha_0 for 'client'.",
                    tools=t_single,
                    expected_calls=[{"name": "single_fn_0", "arguments": {"item": "client"}}],
                )
            )

    for i in range(12):
        four_tools = [
            {
                "name": f"m_fn_{i}_{j}",
                "description": f"Multi tool {j}",
                "parameters": {
                    "type": "object",
                    "properties": {"k": {"type": "integer"}},
                    "required": ["k"],
                },
            }
            for j in range(4)
        ]
        candidates.append(
            RawCandidate(
                source_dataset="Team-ACE/ToolACE",
                source_row_id=f"m_{i}",
                user_query=f"Select multi handler variant_{i} with code {i + 10}.",
                tools=four_tools,
                expected_calls=[{"name": f"m_fn_{i}_0", "arguments": {"k": i + 10}}],
            )
        )
        # Cross-slice template_fingerprint trap: same toolset + first-10-token skeleton, 2 parallel calls!
        candidates.append(
            RawCandidate(
                source_dataset="Team-ACE/ToolACE",
                source_row_id=f"p_collision_{i}",
                user_query=f"Select multi handler variant_{i} with code {i + 99}.",
                tools=four_tools,
                expected_calls=[
                    {"name": f"m_fn_{i}_0", "arguments": {"k": 1}},
                    {"name": f"m_fn_{i}_1", "arguments": {"k": 2}},
                ],
            )
        )

    for i in range(12):
        p_tools = [
            {
                "name": f"par_fn_{i}",
                "description": "Parallel tool",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        candidates.append(
            RawCandidate(
                source_dataset="Team-ACE/ToolACE",
                source_row_id=f"p_{i}",
                user_query=f"Fetch parallel weather batch_{i} for NYC and LA.",
                tools=p_tools,
                expected_calls=[
                    {"name": f"par_fn_{i}", "arguments": {"city": "NYC"}},
                    {"name": f"par_fn_{i}", "arguments": {"city": "LA"}},
                ],
            )
        )

    for i in range(12):
        abs_tools = [
            {
                "name": f"abs_fn_{i}_{j}",
                "description": f"Abstention distractor {j}",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"],
                },
            }
            for j in range(3)
        ]
        ds = (
            "MadeAgents/xlam-irrelevance-7.5k"
            if i < 9
            else "glaiveai/glaive-function-calling-v2"
        )
        candidates.append(
            RawCandidate(
                source_dataset=ds,
                source_row_id=f"a_{i}",
                user_query=f"Bake rustic sourdough boule recipe variation_{i} at home.",
                tools=abs_tools,
                expected_calls=[],
            )
        )

    # Token counting & normalize_candidate gate tests
    assert load_curation_tokenizer(offline=True) is None
    assert count_chatml_tokens("hello world", tokenizer=None) >= 3

    class _MockEncodeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return list(range(len(text.split())))

    assert count_chatml_tokens("one two three four", tokenizer=_MockEncodeTok()) == 4
    assert normalize_candidate(candidates[0], max_tokens=5) is None  # Over strict tiny budget

    out_dir = tmp_path / "curated_small"
    small_q = {
        "single_tool": 2,
        "multi_tool_selection": 2,
        "parallel_calls": 2,
        "abstention": 2,
    }
    manifest = curate_datasets(
        output_dir=out_dir,
        seed=42,
        schemas_path=SCHEMAS_PATH,
        offline_tokenizer=True,
        candidates=candidates,
        test_quotas=small_q,
        val_quotas=small_q,
        train_quotas={"single_tool": 4, "multi_tool_selection": 4, "parallel_calls": 4, "abstention": 4},
    )
    assert manifest["leakage_audit"]["zero_leakage"] is True
    assert manifest["counts"] == {"train": 16, "val": 8, "test": 8}
    assert leakage_main(["--data-dir", str(out_dir)]) == 0

    # Verify leakage auditor catches within-split and cross-split overlaps
    train_s = load_jsonl_samples(out_dir / "train_2500.jsonl")
    val_s = load_jsonl_samples(out_dir / "val_150.jsonl")
    test_s = load_jsonl_samples(out_dir / "test_50.jsonl")

    with pytest.raises(ValueError, match="within-split duplicate"):
        assert_zero_leakage([train_s[0], train_s[0]], val_s, test_s)

    with pytest.raises(ValueError, match="cross-split sha256 overlap"):
        assert_zero_leakage(train_s, val_s, [train_s[0], *test_s[1:]])

    fp_clone = {
        **test_s[0],
        "user_query": "Different query suffix",
        "sha256": "f" * 64,
        "template_fingerprint": train_s[0]["template_fingerprint"],
    }
    leak_report = audit_split_leakage(train_s, val_s, [fp_clone, *test_s[1:]])
    assert leak_report["zero_leakage"] is False
    assert leak_report["cross_split_fingerprint_overlap_count"] == 1

    # Verify classify_slice, deduplicate_samples, write_jsonl_atomic, and curate_main error handling
    assert classify_slice(test_s[0]["tools"][:1], []) is None
    deduped = deduplicate_samples([train_s[0], train_s[0]])
    assert len(deduped) == 1
    empty_sha = write_jsonl_atomic(tmp_path / "empty.jsonl", [])
    assert empty_sha == hashlib.sha256(b"").hexdigest()
    with pytest.raises(ValueError, match="Insufficient disjoint candidates"):
        stratified_cluster_disjoint_split(
            deduped,
            test_quotas={"single_tool": 5, "multi_tool_selection": 0, "parallel_calls": 0, "abstention": 0},
        )
    assert curate_main(["--output-dir", str(tmp_path / "fail"), "--schemas-path", str(tmp_path / "missing.json")]) == 1
    assert leakage_main(["--data-dir", str(tmp_path / "missing_dir")]) == 1
    nan_jsonl = tmp_path / "nan.jsonl"
    nan_jsonl.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_jsonl_samples(nan_jsonl)

    # Multi-sample cluster prefix truncation (Pass D) in stratified_cluster_disjoint_split
    cluster_tool = [
        {
            "name": "cluster_fn",
            "description": "Cluster tool",
            "parameters": {
                "type": "object",
                "properties": {"v": {"type": "integer"}},
                "required": ["v"],
            },
        }
    ]
    clustered_pool = [
        {
            "slice": "single_tool",
            "source_dataset": "Team-ACE/ToolACE",
            "source_row_id": f"c_{idx}",
            "user_query": f"Fetch identical skeleton prefix item number {idx} from store {idx * 10}",
            "tools": cluster_tool,
            "expected_calls": [{"name": "cluster_fn", "arguments": {"v": idx}}],
        }
        for idx in range(1, 6)
    ] + [
        {
            "slice": "single_tool",
            "source_dataset": "Team-ACE/ToolACE",
            "source_row_id": f"d_{idx}",
            "user_query": f"Distinct second cluster skeleton query token {idx} value {idx * 10}",
            "tools": cluster_tool,
            "expected_calls": [{"name": "cluster_fn", "arguments": {"v": idx + 100}}],
        }
        for idx in range(1, 6)
    ] + [
        {
            "slice": "single_tool",
            "source_dataset": "Team-ACE/ToolACE",
            "source_row_id": f"e_{idx}",
            "user_query": f"Distinct third cluster skeleton query token {idx} value {idx * 10}",
            "tools": cluster_tool,
            "expected_calls": [{"name": "cluster_fn", "arguments": {"v": idx + 200}}],
        }
        for idx in range(1, 6)
    ]
    tr_c, va_c, te_c = stratified_cluster_disjoint_split(
        clustered_pool,
        seed=42,
        test_quotas={"single_tool": 2, "multi_tool_selection": 0, "parallel_calls": 0, "abstention": 0},
        val_quotas={"single_tool": 2, "multi_tool_selection": 0, "parallel_calls": 0, "abstention": 0},
        train_quotas={"single_tool": 3, "multi_tool_selection": 0, "parallel_calls": 0, "abstention": 0},
    )
    assert assert_zero_leakage(tr_c, va_c, te_c)["zero_leakage"] is True
    assert compute_sample_sha256("q", test_s[0]["tools"], []) != compute_template_fingerprint("q", test_s[0]["tools"])


def test_live_curated_processed_splits_integrity_and_zero_leakage(
    schema_validator_factory: Any,
) -> None:
    """LIVE INTEGRITY GATE on `/tmp/Finetuning/data/processed/{train_2500,val_150,test_50}.jsonl`."""
    manifest_path = PROCESSED_DATA_DIR / "manifest.json"
    test_path = PROCESSED_DATA_DIR / "test_50.jsonl"
    val_path = PROCESSED_DATA_DIR / "val_150.jsonl"
    train_path = PROCESSED_DATA_DIR / "train_2500.jsonl"

    assert manifest_path.is_file(), f"Missing curated manifest.json at {manifest_path}"
    assert test_path.is_file(), f"Missing curated test_50.jsonl at {test_path}"
    assert val_path.is_file(), f"Missing curated val_150.jsonl at {val_path}"
    assert train_path.is_file(), f"Missing curated train_2500.jsonl at {train_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == manifest["test_set_sha256"]
    assert hashlib.sha256(val_path.read_bytes()).hexdigest() == manifest["val_sha256"]
    assert hashlib.sha256(train_path.read_bytes()).hexdigest() == manifest["train_sha256"]

    sample_validator = schema_validator_factory("DatasetSample")

    test_samples = load_jsonl_samples(test_path)
    val_samples = load_jsonl_samples(val_path)
    train_samples = load_jsonl_samples(train_path)

    assert len(test_samples) == 50
    assert len(val_samples) == 150
    assert len(train_samples) == 2500

    assert dict(Counter(s["slice"] for s in test_samples)) == {
        "single_tool": 12,
        "multi_tool_selection": 14,
        "parallel_calls": 12,
        "abstention": 12,
    }
    assert dict(Counter(s["slice"] for s in val_samples)) == {
        "single_tool": 36,
        "multi_tool_selection": 42,
        "parallel_calls": 36,
        "abstention": 36,
    }
    assert dict(Counter(s["slice"] for s in train_samples)) == {
        "single_tool": 600,
        "multi_tool_selection": 700,
        "parallel_calls": 600,
        "abstention": 600,
    }

    for split_records in (test_samples, val_samples, train_samples):
        for record in split_records:
            sample_validator.validate(record)
            for tool in record["tools"]:
                Draft202012Validator.check_schema(tool["parameters"])

    leakage_report = assert_zero_leakage(train_samples, val_samples, test_samples)
    assert leakage_report["zero_leakage"] is True
    assert leakage_report["within_split_duplicate_count"] == 0
    assert leakage_report["cross_split_sha256_overlap_count"] == 0
    assert leakage_report["cross_split_fingerprint_overlap_count"] == 0
