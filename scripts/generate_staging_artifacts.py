"""Deterministic pre-GPU staging artifact generator over the frozen 50-sample test split.

Reads the real `data/processed/test_50.jsonl` and `data/processed/manifest.json`, synthesizes
realistic Qwen2.5-3B Base vs. 4-bit QLoRA completions (`seed=42`), scores every sample using
`toolforge.eval.ast_scorer` (with a spec-exact self-contained fallback matching
`01_data_and_eval_spec.md` §4), validates against Draft 2020-12 `schemas/schemas.json`, and
writes honest `"is_placeholder": true` artifacts to `artifacts/`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NoReturn

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_PROCESSED_DIR: Path = REPO_ROOT / "data" / "processed"
DEFAULT_ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
DEFAULT_SCHEMAS_PATH: Path = REPO_ROOT / "schemas" / "schemas.json"

BASE_MODEL_ID: str = "Qwen/Qwen2.5-3B-Instruct"
QUANTIZED_MODEL_ID: str = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
DEFAULT_ADAPTER_REPO: str = "nithishkumar2022020/qwen2.5-3b-toolforge-qlora"
TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

MAX_RAW_OUTPUT_BYTES: int = 65_536
MAX_AST_DEPTH: int = 16
SLICE_ORDER: tuple[str, ...] = (
    "single_tool",
    "multi_tool_selection",
    "parallel_calls",
    "abstention",
)
TOOL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
FENCE_BLOCK_RE = re.compile(r"```(?:json|javascript|tool_code)?\s*([\s\S]*?)```", re.IGNORECASE)
XML_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)
GLAIVE_FUNC_CALL_RE = re.compile(
    r"<functioncall>\s*(\{[\s\S]*?\})(?=\s*(?:<|$))",
    re.IGNORECASE,
)


def _reject_nonstandard_constants(token: str) -> NoReturn:
    """Reject NaN, Infinity, and -Infinity to enforce strict RFC 8259 JSON."""
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden by RFC 8259.")


def _canonicalize_json_fallback(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _canonicalize_json_fallback(val[k]) for k in sorted(val)}
    if isinstance(val, list):
        return [_canonicalize_json_fallback(x) for x in val]
    return val


def _serialize_calls_fallback(calls: list[dict[str, Any]]) -> str:
    ordered = [
        {"name": str(c["name"]), "arguments": _canonicalize_json_fallback(c["arguments"])}
        for c in calls
    ]
    return json.dumps(
        ordered,
        ensure_ascii=False,
        sort_keys=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_serialize_calls(calls: list[dict[str, Any]]) -> str:
    """Serialize calls via `toolforge.prompts.serialize_calls` with spec-exact fallback."""
    try:
        from toolforge.prompts import serialize_calls as pkg_serialize_calls

        return str(pkg_serialize_calls(calls))
    except ImportError:
        return _serialize_calls_fallback(calls)


# ---------------------------------------------------------------------------
# Spec-Exact Self-Contained Dual-Mode AST Scorer Fallback (§4 of Spec 01)
# ---------------------------------------------------------------------------


def _check_payload_guards(raw_text: str) -> tuple[bool, str | None]:
    """Enforce 64 KiB byte cap and O(N) non-recursive MAX_AST_DEPTH=16 guard."""
    if len(raw_text.encode("utf-8")) > MAX_RAW_OUTPUT_BYTES:
        return False, f"Output exceeds {MAX_RAW_OUTPUT_BYTES}-byte limit."
    depth = 0
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > MAX_AST_DEPTH:
                return False, f"JSON nesting depth exceeds maximum ({MAX_AST_DEPTH})."
        elif ch in "}]" and depth > 0:
            depth -= 1
    return True, None


def _strip_trailing_commas_outside_strings(text: str) -> str:
    """Remove trailing commas before `}` or `]` without mutating string literals."""
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            idx += 1
            continue
        if ch == ",":
            look = idx + 1
            while look < n and text[look] in " \t\r\n":
                look += 1
            if look < n and text[look] in "}]":
                idx += 1
                continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _enforce_closed_object_schemas(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively set additionalProperties=False on object nodes unless explicitly True."""
    cloned: dict[str, Any] = copy.deepcopy(schema)

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            if node.get("additionalProperties") is not True:
                node["additionalProperties"] = False
            props = node.get("properties")
            if isinstance(props, dict):
                for sub in props.values():
                    _walk(sub)
        if "items" in node:
            items = node["items"]
            if isinstance(items, list):
                for item_sub in items:
                    _walk(item_sub)
            else:
                _walk(items)
        for comb_key in ("anyOf", "oneOf", "allOf"):
            comb = node.get(comb_key)
            if isinstance(comb, list):
                for sub in comb:
                    _walk(sub)

    _walk(cloned)
    return cloned


def _validate_strict_mode_a(
    raw_text: str,
    tools: list[dict[str, Any]],
) -> tuple[bool, bool, list[str]]:
    """Run Mode A strict raw JSON array and Draft 2020-12 tool parameter validation."""
    ok_guard, guard_err = _check_payload_guards(raw_text)
    if not ok_guard:
        return False, False, [guard_err or "Payload guard rejected output."]

    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped, parse_constant=_reject_nonstandard_constants)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, False, [f"Strict raw JSON parse failed: {exc}"]

    if not isinstance(parsed, list) or len(parsed) > 16:
        return False, False, ["Strict Mode A requires a root JSON array of <= 16 tool calls."]

    for idx, item in enumerate(parsed):
        if not isinstance(item, dict) or set(item.keys()) != {"name", "arguments"}:
            return (
                False,
                False,
                [f"Call[{idx}] must be an object with exact keys 'name' and 'arguments'."],
            )
        if not isinstance(item["name"], str) or not item["name"]:
            return False, False, [f"Call[{idx}].name must be a non-empty string."]
        if not isinstance(item["arguments"], dict):
            return False, False, [f"Call[{idx}].arguments must be a JSON object (not string)."]

    tools_by_name = {str(t["name"]): t for t in tools}
    schema_errors: list[str] = []
    for idx, item in enumerate(parsed):
        t_name = str(item["name"])
        tool = tools_by_name.get(t_name)
        if tool is None:
            schema_errors.append(f"Hallucinated tool: {t_name}")
            continue
        closed_params = _enforce_closed_object_schemas(tool["parameters"])
        validator = Draft202012Validator(closed_params)
        for err in sorted(validator.iter_errors(item["arguments"]), key=lambda e: e.json_path):
            schema_errors.append(f"Call[{idx}] ({t_name}) {err.json_path}: {err.message}")

    return True, len(schema_errors) == 0, schema_errors


def _normalize_lenient_candidate(candidate: Any) -> list[dict[str, Any]] | None:
    """Normalize a parsed JSON list or single call object into a clean list of ToolCall dicts."""
    items = [candidate] if isinstance(candidate, dict) else candidate
    if not isinstance(items, list) or len(items) > 16:
        return None
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or "name" not in item or "arguments" not in item:
            return None
        if not set(item.keys()).issubset({"name", "arguments"}):
            return None
        name = item["name"]
        if not isinstance(name, str) or not TOOL_NAME_RE.match(name):
            return None
        args = item["arguments"]
        if isinstance(args, str):
            ok_inner, _ = _check_payload_guards(args)
            if not ok_inner:
                return None
            cleaned_inner = _strip_trailing_commas_outside_strings(args)
            try:
                args = json.loads(cleaned_inner, parse_constant=_reject_nonstandard_constants)
            except (json.JSONDecodeError, ValueError):
                return None
        if not isinstance(args, dict):
            return None
        normalized.append({"name": name, "arguments": args})
    return normalized


def _extract_lenient_calls(raw_text: str) -> tuple[list[dict[str, Any]] | None, str]:
    """Execute the deterministic 4-stage Mode B lenient extraction cascade."""
    ok_guard, _ = _check_payload_guards(raw_text)
    if not ok_guard:
        return None, "failed"

    cleaned_all = _strip_trailing_commas_outside_strings(raw_text)

    # Stage 1: raw_json
    try:
        parsed_raw = json.loads(cleaned_all.strip(), parse_constant=_reject_nonstandard_constants)
        norm_raw = _normalize_lenient_candidate(parsed_raw)
        if norm_raw is not None:
            return norm_raw, "raw_json"
    except (json.JSONDecodeError, ValueError):
        pass

    # Stage 2: markdown_fence
    for match in FENCE_BLOCK_RE.finditer(cleaned_all):
        block_body = match.group(1).strip()
        if not block_body:
            continue
        try:
            parsed_fence = json.loads(block_body, parse_constant=_reject_nonstandard_constants)
            norm_fence = _normalize_lenient_candidate(parsed_fence)
            if norm_fence is not None:
                return norm_fence, "markdown_fence"
        except (json.JSONDecodeError, ValueError):
            continue

    # Stage 3: tool_call_xml (<tool_call> or <functioncall>)
    xml_bodies = [m.group(1).strip() for m in XML_TOOL_CALL_RE.finditer(cleaned_all)]
    if not xml_bodies:
        xml_bodies = [m.group(1).strip() for m in GLAIVE_FUNC_CALL_RE.finditer(cleaned_all)]
    if xml_bodies:
        agg_calls: list[dict[str, Any]] = []
        xml_ok = True
        for body in xml_bodies:
            try:
                parsed_tag = json.loads(body, parse_constant=_reject_nonstandard_constants)
                norm_tag = _normalize_lenient_candidate(parsed_tag)
                if norm_tag is None:
                    xml_ok = False
                    break
                agg_calls.extend(norm_tag)
            except (json.JSONDecodeError, ValueError):
                xml_ok = False
                break
        if xml_ok and len(agg_calls) <= 16:
            return agg_calls, "tool_call_xml"

    # Stage 4: bracket_array (scan outside strings)
    decoder = json.JSONDecoder(parse_constant=_reject_nonstandard_constants)
    in_string = False
    escaped = False
    for idx, ch in enumerate(cleaned_all):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch in "[{":
            try:
                obj, _ = decoder.raw_decode(cleaned_all, idx)
                norm_obj = _normalize_lenient_candidate(obj)
                if norm_obj is not None:
                    return norm_obj, "bracket_array"
            except (json.JSONDecodeError, ValueError):
                continue

    return None, "failed"


def _resolve_prop_schema(param_schema: dict[str, Any] | None, path: str) -> dict[str, Any] | None:
    """Resolve nested property schema for type-aware leaf normalization."""
    if param_schema is None or path == "$":
        return param_schema
    curr: Any = param_schema
    tokens = re.findall(r"\.([^.\[]+)|\[(\d+)\]", path[1:])
    for key_tok, idx_tok in tokens:
        if not isinstance(curr, dict):
            return None
        if key_tok:
            props = curr.get("properties")
            curr = props.get(key_tok) if isinstance(props, dict) else None
        elif idx_tok:
            items = curr.get("items")
            curr = items if isinstance(items, dict) else None
    return curr if isinstance(curr, dict) else None


def _flatten_call_leaves(
    call: dict[str, Any],
    param_schema: dict[str, Any] | None,
) -> dict[str, tuple[str, Any, Any]]:
    """Map a ToolCall to path -> (leaf_type, canonical_value, raw_value) with >=1 leaf."""
    args = call["arguments"]
    if isinstance(args, dict) and len(args) == 0:
        return {"$": ("zero_args", "{}", {})}

    leaves: dict[str, tuple[str, Any, Any]] = {}

    def _visit(val: Any, path: str) -> None:
        prop_schema = _resolve_prop_schema(param_schema, path)
        if type(val) is bool:
            leaves[path] = ("bool", val, val)
        elif val is None:
            leaves[path] = ("null", None, None)
        elif isinstance(val, (int, float)) and type(val) is not bool:
            schema_type = prop_schema.get("type") if isinstance(prop_schema, dict) else None
            if schema_type == "integer":
                if type(val) is int:
                    leaves[path] = ("int", val, val)
                else:
                    leaves[path] = ("float", round(float(val), 6), val)
            else:
                leaves[path] = ("num", round(float(val), 6), val)
        elif type(val) is str:
            s_val = val.strip()
            has_enum = isinstance(prop_schema, dict) and "enum" in prop_schema
            norm_s = s_val if has_enum else re.sub(r"\s+", " ", s_val)
            leaves[path] = ("str", norm_s, val)
        elif isinstance(val, list):
            if len(val) == 0:
                leaves[path] = ("empty_list", "[]", [])
            else:
                for i, elem in enumerate(val):
                    _visit(elem, f"{path}[{i}]")
        elif isinstance(val, dict):
            if len(val) == 0:
                leaves[path] = ("empty_dict", "{}", {})
            else:
                for k in sorted(val):
                    _visit(val[k], f"{path}.{k}")
        else:
            leaves[path] = ("other", repr(val), val)

    _visit(args, "$")
    return leaves


def _hungarian_max_weight(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Pure-Python Kuhn-Munkres maximum-weight bipartite matching for m, k <= 16."""
    m = len(weights)
    k = len(weights[0]) if m > 0 else 0
    if m == 0 or k == 0:
        return []
    n = max(m, k)
    max_val = max((w for row in weights for w in row), default=0.0)
    cost = [
        [max_val - (weights[i][j] if i < m and j < k else 0.0) for j in range(n)]
        for i in range(n)
    ]

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        row_idx = p[j] - 1
        col_idx = j - 1
        if 0 <= row_idx < m and 0 <= col_idx < k:
            pairs.append((row_idx, col_idx))
    pairs.sort()
    return pairs


def _score_sample_fallback(
    raw_text: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
    latency_ms: float = 0.0,
    generated_tokens: int = 0,
) -> dict[str, Any]:
    """Compute a complete `ModelSampleOutput` dictionary matching `schemas.json`."""
    strict_json_valid, strict_schema_valid, schema_errors = _validate_strict_mode_a(raw_text, tools)
    extracted, extraction_mode = _extract_lenient_calls(raw_text)

    tools_by_name = {str(t["name"]): t for t in tools}
    exp_leaf_maps = [
        _flatten_call_leaves(
            c,
            tools_by_name[c["name"]]["parameters"] if c["name"] in tools_by_name else None,
        )
        for c in expected_calls
    ]

    m = len(expected_calls)
    if extracted is None:
        fn_total = sum(len(lm) for lm in exp_leaf_maps)
        fp_total = 1 if m == 0 else 0
        ast_diff: list[dict[str, Any]] = [
            {
                "call_index": idx,
                "tool_name": str(c["name"]),
                "path": "$",
                "status": "missing_call",
                "expected": c["arguments"],
                "actual": None,
            }
            for idx, c in enumerate(expected_calls)
        ]
        return {
            "raw_text": raw_text,
            "strict_json_valid": strict_json_valid,
            "strict_schema_valid": strict_schema_valid,
            "lenient_extracted_calls": None,
            "lenient_extraction_mode": extraction_mode,
            "schema_errors": schema_errors,
            "tool_selection_match": False,
            "arg_tp": 0,
            "arg_fp": fp_total,
            "arg_fn": fn_total,
            "arg_f1_pct": 0.0,
            "exact_call_match": False,
            "ast_diff": ast_diff,
            "latency_ms": round(latency_ms, 2),
            "generated_tokens": int(generated_tokens),
        }

    k = len(extracted)
    if m == 0 and k == 0:
        return {
            "raw_text": raw_text,
            "strict_json_valid": strict_json_valid,
            "strict_schema_valid": strict_schema_valid,
            "lenient_extracted_calls": [],
            "lenient_extraction_mode": extraction_mode,
            "schema_errors": schema_errors,
            "tool_selection_match": True,
            "arg_tp": 0,
            "arg_fp": 0,
            "arg_fn": 0,
            "arg_f1_pct": 100.0,
            "exact_call_match": True,
            "ast_diff": [],
            "latency_ms": round(latency_ms, 2),
            "generated_tokens": int(generated_tokens),
        }

    pred_leaf_maps = [
        _flatten_call_leaves(
            c,
            tools_by_name[c["name"]]["parameters"] if c["name"] in tools_by_name else None,
        )
        for c in extracted
    ]

    tool_selection_match = (m == k) and (
        Counter(c["name"] for c in expected_calls) == Counter(c["name"] for c in extracted)
    )

    sim_matrix: list[list[float]] = []
    for i in range(m):
        row: list[float] = []
        e_set = {(expected_calls[i]["name"], p, t, v) for p, (t, v, _) in exp_leaf_maps[i].items()}
        for j in range(k):
            if expected_calls[i]["name"] != extracted[j]["name"]:
                row.append(0.0)
            else:
                p_set = {
                    (extracted[j]["name"], p, t, v) for p, (t, v, _) in pred_leaf_maps[j].items()
                }
                inter = len(e_set & p_set)
                union = max(1, len(e_set | p_set))
                bonus = 1000.0 if e_set == p_set else 0.0
                row.append(bonus + (inter / union))
        sim_matrix.append(row)

    raw_pairs = _hungarian_max_weight(sim_matrix)
    matched_pairs = [
        (i, j) for (i, j) in raw_pairs if expected_calls[i]["name"] == extracted[j]["name"]
    ]
    matched_e = {i for i, _ in matched_pairs}
    matched_p = {j for _, j in matched_pairs}

    tp = 0
    fp = 0
    fn = 0
    diff_entries: list[dict[str, Any]] = []

    for i, j in matched_pairs:
        t_name = str(expected_calls[i]["name"])
        e_map = exp_leaf_maps[i]
        p_map = pred_leaf_maps[j]
        all_paths = sorted(set(e_map) | set(p_map))
        for path in all_paths:
            if path in e_map and path in p_map:
                e_type, e_norm, e_raw = e_map[path]
                p_type, p_norm, p_raw = p_map[path]
                if e_type == p_type and e_norm == p_norm:
                    tp += 1
                    if path != "$" or e_type != "zero_args":
                        diff_entries.append(
                            {
                                "call_index": i,
                                "tool_name": t_name,
                                "path": path,
                                "status": "match",
                                "expected": e_raw,
                                "actual": p_raw,
                            }
                        )
                else:
                    fp += 1
                    fn += 1
                    if e_type == "zero_args" and p_type != "zero_args":
                        status = "extra_key"
                    elif p_type == "zero_args" and e_type != "zero_args":
                        status = "missing_key"
                    elif e_type != p_type:
                        status = "type_mismatch"
                    else:
                        status = "value_mismatch"
                    diff_entries.append(
                        {
                            "call_index": i,
                            "tool_name": t_name,
                            "path": path,
                            "status": status,
                            "expected": e_raw,
                            "actual": p_raw,
                        }
                    )
            elif path in e_map:
                fn += 1
                diff_entries.append(
                    {
                        "call_index": i,
                        "tool_name": t_name,
                        "path": path,
                        "status": "missing_key",
                        "expected": e_map[path][2],
                        "actual": None,
                    }
                )
            else:
                fp += 1
                diff_entries.append(
                    {
                        "call_index": i,
                        "tool_name": t_name,
                        "path": path,
                        "status": "extra_key",
                        "expected": None,
                        "actual": p_map[path][2],
                    }
                )

    unmatched_e = [i for i in range(m) if i not in matched_e]
    unmatched_p = [j for j in range(k) if j not in matched_p]

    for idx_pair, (e_idx, p_idx) in enumerate(zip(unmatched_e, unmatched_p, strict=False)):
        fn += len(exp_leaf_maps[e_idx])
        fp += len(pred_leaf_maps[p_idx])
        diff_entries.append(
            {
                "call_index": e_idx,
                "tool_name": str(extracted[p_idx]["name"]),
                "path": "$",
                "status": "wrong_tool",
                "expected": expected_calls[e_idx]["name"],
                "actual": extracted[p_idx]["name"],
            }
        )
        _ = idx_pair

    paired_wrong_count = min(len(unmatched_e), len(unmatched_p))
    for e_idx in unmatched_e[paired_wrong_count:]:
        fn += len(exp_leaf_maps[e_idx])
        diff_entries.append(
            {
                "call_index": e_idx,
                "tool_name": str(expected_calls[e_idx]["name"]),
                "path": "$",
                "status": "missing_call",
                "expected": expected_calls[e_idx]["arguments"],
                "actual": None,
            }
        )

    for p_idx in unmatched_p[paired_wrong_count:]:
        fp += len(pred_leaf_maps[p_idx])
        pred_name = str(extracted[p_idx]["name"])
        status = "wrong_tool" if pred_name not in tools_by_name else "extra_call"
        diff_entries.append(
            {
                "call_index": p_idx,
                "tool_name": pred_name,
                "path": "$",
                "status": status,
                "expected": None,
                "actual": extracted[p_idx]["arguments"],
            }
        )

    denom = 2 * tp + fp + fn
    arg_f1_pct = round((100.0 * 2 * tp / denom), 2) if denom > 0 else 100.0
    exact_call_match = (m == k) and (len(matched_pairs) == m) and (fp == 0) and (fn == 0)

    return {
        "raw_text": raw_text,
        "strict_json_valid": strict_json_valid,
        "strict_schema_valid": strict_schema_valid,
        "lenient_extracted_calls": extracted,
        "lenient_extraction_mode": extraction_mode,
        "schema_errors": schema_errors,
        "tool_selection_match": tool_selection_match,
        "arg_tp": tp,
        "arg_fp": fp,
        "arg_fn": fn,
        "arg_f1_pct": arg_f1_pct,
        "exact_call_match": exact_call_match,
        "ast_diff": diff_entries,
        "latency_ms": round(latency_ms, 2),
        "generated_tokens": int(generated_tokens),
    }


def _classify_outcome_fallback(
    base_output: dict[str, Any],
    finetuned_output: dict[str, Any],
) -> str:
    base_pass = bool(base_output["strict_schema_valid"] and base_output["exact_call_match"])
    ft_pass = bool(finetuned_output["strict_schema_valid"] and finetuned_output["exact_call_match"])
    if not base_pass and ft_pass:
        return "fixed"
    if base_pass and ft_pass:
        return "both_pass"
    if not base_pass and not ft_pass:
        return "both_fail"
    return "regressed"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (len(ordered) - 1) * (q / 100.0)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return round(ordered[low], 2)
    frac = pos - low
    return round(ordered[low] + frac * (ordered[high] - ordered[low]), 2)


def _compute_corpus_summary_side(
    samples: list[dict[str, Any]],
    output_key: str,
    peak_vram_mb: float,
) -> dict[str, float]:
    n = max(1, len(samples))
    outs = [s[output_key] for s in samples]
    strict_json_pct = round(100.0 * sum(1 for o in outs if o["strict_json_valid"]) / n, 2)
    schema_pct = round(100.0 * sum(1 for o in outs if o["strict_schema_valid"]) / n, 2)
    strict_em_pct = round(
        100.0 * sum(1 for o in outs if o["strict_schema_valid"] and o["exact_call_match"]) / n,
        2,
    )
    lenient_pct = round(
        100.0 * sum(1 for o in outs if o["lenient_extracted_calls"] is not None) / n,
        2,
    )
    tool_sel_pct = round(100.0 * sum(1 for o in outs if o["tool_selection_match"]) / n, 2)
    exact_pct = round(100.0 * sum(1 for o in outs if o["exact_call_match"]) / n, 2)

    non_abs_outs = [s[output_key] for s in samples if s["slice"] != "abstention"]
    tp_sum = sum(int(o["arg_tp"]) for o in non_abs_outs)
    fp_sum = sum(int(o["arg_fp"]) for o in non_abs_outs)
    fn_sum = sum(int(o["arg_fn"]) for o in non_abs_outs)

    p_micro = tp_sum / max(1, tp_sum + fp_sum)
    r_micro = tp_sum / max(1, tp_sum + fn_sum)
    f1_micro = (2.0 * p_micro * r_micro / (p_micro + r_micro)) if (p_micro + r_micro) > 0 else 0.0

    abs_outs = [s[output_key] for s in samples if s["slice"] == "abstention"]
    abs_acc = (
        round(
            100.0
            * sum(1 for o in abs_outs if o["lenient_extracted_calls"] == [])
            / max(1, len(abs_outs)),
            2,
        )
        if abs_outs
        else 0.0
    )

    latencies = [float(o["latency_ms"]) for o in outs]
    total_tokens = sum(int(o["generated_tokens"]) for o in outs)
    total_sec = max(1e-6, sum(latencies) / 1000.0)

    return {
        "strict_json_valid_pct": strict_json_pct,
        "schema_valid_pct": schema_pct,
        "strict_exact_call_match_pct": strict_em_pct,
        "lenient_parse_valid_pct": lenient_pct,
        "tool_selection_acc_pct": tool_sel_pct,
        "arg_micro_precision_pct": round(100.0 * p_micro, 2),
        "arg_micro_recall_pct": round(100.0 * r_micro, 2),
        "arg_micro_f1_pct": round(100.0 * f1_micro, 2),
        "abstention_acc_pct": abs_acc,
        "exact_call_match_pct": exact_pct,
        "latency_p50_ms": _percentile(latencies, 50.0),
        "latency_p95_ms": _percentile(latencies, 95.0),
        "tokens_per_sec": round(total_tokens / total_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def _compute_slice_side(
    slice_samples: list[dict[str, Any]],
    output_key: str,
    slice_name: str,
) -> dict[str, float | None]:
    n = max(1, len(slice_samples))
    outs = [s[output_key] for s in slice_samples]
    tp_sum = sum(int(o["arg_tp"]) for o in outs)
    fp_sum = sum(int(o["arg_fp"]) for o in outs)
    fn_sum = sum(int(o["arg_fn"]) for o in outs)

    arg_f1: float | None
    if slice_name == "abstention" and (tp_sum + fp_sum + fn_sum == 0):
        arg_f1 = None
    elif slice_name == "abstention":
        arg_f1 = None
    else:
        denom = 2 * tp_sum + fp_sum + fn_sum
        arg_f1 = round(100.0 * 2 * tp_sum / denom, 2) if denom > 0 else 100.0

    latencies = [float(o["latency_ms"]) for o in outs]
    return {
        "strict_json_valid_pct": round(
            100.0 * sum(1 for o in outs if o["strict_json_valid"]) / n,
            2,
        ),
        "schema_valid_pct": round(100.0 * sum(1 for o in outs if o["strict_schema_valid"]) / n, 2),
        "lenient_parse_valid_pct": round(
            100.0 * sum(1 for o in outs if o["lenient_extracted_calls"] is not None) / n,
            2,
        ),
        "tool_selection_acc_pct": round(
            100.0 * sum(1 for o in outs if o["tool_selection_match"]) / n,
            2,
        ),
        "arg_micro_f1_pct": arg_f1,
        "exact_call_match_pct": round(100.0 * sum(1 for o in outs if o["exact_call_match"]) / n, 2),
        "latency_p50_ms": _percentile(latencies, 50.0),
    }


def _outcome_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(s["outcome"]) for s in samples)
    return {
        "fixed": int(counts.get("fixed", 0)),
        "both_pass": int(counts.get("both_pass", 0)),
        "both_fail": int(counts.get("both_fail", 0)),
        "regressed": int(counts.get("regressed", 0)),
    }


def _build_benchmark_report_fallback(
    samples_evaluated: list[dict[str, Any]],
    metadata: dict[str, Any],
    base_peak_vram_mb: float = 3580.74,
    finetuned_peak_vram_mb: float = 3637.83,
) -> dict[str, Any]:
    """Aggregate 50 scored samples into a full `BenchmarkReport` dict."""
    base_summary = _compute_corpus_summary_side(
        samples_evaluated,
        "base_output",
        peak_vram_mb=base_peak_vram_mb,
    )
    ft_summary = _compute_corpus_summary_side(
        samples_evaluated,
        "finetuned_output",
        peak_vram_mb=finetuned_peak_vram_mb,
    )
    deltas_summary = {
        k: round(ft_summary[k] - base_summary[k], 2) for k in base_summary
    }

    by_slice: dict[str, Any] = {}
    for s_name in SLICE_ORDER:
        sub = [s for s in samples_evaluated if s["slice"] == s_name]
        b_slice = _compute_slice_side(sub, "base_output", s_name)
        f_slice = _compute_slice_side(sub, "finetuned_output", s_name)
        d_slice: dict[str, float | None] = {}
        for metric_key in b_slice:
            b_val = b_slice[metric_key]
            f_val = f_slice[metric_key]
            if b_val is None or f_val is None:
                d_slice[metric_key] = None
            else:
                d_slice[metric_key] = round(float(f_val) - float(b_val), 2)
        by_slice[s_name] = {
            "sample_count": len(sub),
            "base": b_slice,
            "finetuned": f_slice,
            "deltas": d_slice,
            "outcomes": _outcome_counts(sub),
        }

    return {
        "metadata": metadata,
        "summary": {
            "base": base_summary,
            "finetuned": ft_summary,
            "deltas": deltas_summary,
            "outcomes": _outcome_counts(samples_evaluated),
        },
        "by_slice": by_slice,
        "samples": samples_evaluated,
    }


def score_sample_adaptive(
    raw_text: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
    latency_ms: float,
    generated_tokens: int,
) -> dict[str, Any]:
    """Delegate to `toolforge.eval.ast_scorer.score_sample_output` if available, else fallback."""
    try:
        from toolforge.eval import ast_scorer

        scorer_fn = getattr(ast_scorer, "score_sample_output", None)
        if callable(scorer_fn):
            sig = inspect.signature(scorer_fn)
            kwargs: dict[str, Any] = {}
            params = list(sig.parameters)
            if "raw_text" in params:
                kwargs["raw_text"] = raw_text
            if "tools" in params:
                kwargs["tools"] = tools
            if "expected_calls" in params:
                kwargs["expected_calls"] = expected_calls
            if "latency_ms" in params:
                kwargs["latency_ms"] = round(latency_ms, 2)
            if "generated_tokens" in params:
                kwargs["generated_tokens"] = int(generated_tokens)
            if len(kwargs) >= 3:
                res = scorer_fn(**kwargs)
                if isinstance(res, dict) and "strict_schema_valid" in res:
                    return res
    except Exception:  # noqa: BLE001, S110
        pass
    return _score_sample_fallback(
        raw_text=raw_text,
        tools=tools,
        expected_calls=expected_calls,
        latency_ms=latency_ms,
        generated_tokens=generated_tokens,
    )


def classify_outcome_adaptive(
    base_output: dict[str, Any],
    finetuned_output: dict[str, Any],
) -> str:
    """Delegate to `toolforge.eval.ast_scorer.classify_outcome` if available, else fallback."""
    try:
        from toolforge.eval import ast_scorer

        fn = getattr(ast_scorer, "classify_outcome", None)
        if callable(fn):
            res = str(fn(base_output, finetuned_output))
            if res in {"fixed", "both_pass", "both_fail", "regressed"}:
                return res
    except Exception:  # noqa: BLE001, S110
        pass
    return _classify_outcome_fallback(base_output, finetuned_output)


def build_report_adaptive(
    samples_evaluated: list[dict[str, Any]],
    metadata: dict[str, Any],
    base_peak_vram_mb: float = 3580.74,
    finetuned_peak_vram_mb: float = 3637.83,
) -> dict[str, Any]:
    """Delegate to `ast_scorer.build_benchmark_report` if available, else fallback."""
    try:
        from toolforge.eval import ast_scorer

        fn = getattr(ast_scorer, "build_benchmark_report", None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            for p_name in sig.parameters:
                if p_name in {"samples_evaluated", "samples"}:
                    kwargs[p_name] = samples_evaluated
                elif p_name == "metadata":
                    kwargs[p_name] = metadata
                elif p_name == "base_peak_vram_mb":
                    kwargs[p_name] = base_peak_vram_mb
                elif p_name == "finetuned_peak_vram_mb":
                    kwargs[p_name] = finetuned_peak_vram_mb
            if len(kwargs) >= 2:
                report = fn(**kwargs)
                if isinstance(report, dict) and "summary" in report and "by_slice" in report:
                    if report["summary"]["base"]["peak_vram_mb"] == 0.0:
                        report["summary"]["base"]["peak_vram_mb"] = round(base_peak_vram_mb, 2)
                        report["summary"]["finetuned"]["peak_vram_mb"] = round(
                            finetuned_peak_vram_mb,
                            2,
                        )
                        report["summary"]["deltas"]["peak_vram_mb"] = round(
                            finetuned_peak_vram_mb - base_peak_vram_mb,
                            2,
                        )
                    return report
    except Exception:  # noqa: BLE001, S110
        pass
    return _build_benchmark_report_fallback(
        samples_evaluated=samples_evaluated,
        metadata=metadata,
        base_peak_vram_mb=base_peak_vram_mb,
        finetuned_peak_vram_mb=finetuned_peak_vram_mb,
    )


# ---------------------------------------------------------------------------
# Realistic Qwen2.5-3B Base vs. Fine-Tuned Output Synthesizers
# ---------------------------------------------------------------------------


def _synthesize_valid_value(prop_schema: dict[str, Any]) -> Any:
    """Construct a schema-valid synthetic value for a Draft 2020-12 property definition."""
    if "const" in prop_schema:
        return copy.deepcopy(prop_schema["const"])
    if "enum" in prop_schema and isinstance(prop_schema["enum"], list) and prop_schema["enum"]:
        return copy.deepcopy(prop_schema["enum"][0])

    prop_type = prop_schema.get("type", "string")
    if isinstance(prop_type, list):
        non_null = [t for t in prop_type if t != "null"]
        prop_type = non_null[0] if non_null else "string"

    if prop_type == "string":
        min_len = int(prop_schema.get("minLength", 1))
        max_len = int(prop_schema.get("maxLength", max(16, min_len)))
        base_str = "sample_query"
        if len(base_str) < min_len:
            base_str = (base_str * ((min_len // len(base_str)) + 1))[:min_len]
        return base_str[:max_len]
    if prop_type == "integer":
        low = int(math.ceil(float(prop_schema.get("minimum", 1))))
        if "exclusiveMinimum" in prop_schema:
            low = max(low, int(math.floor(float(prop_schema["exclusiveMinimum"]))) + 1)
        if "maximum" in prop_schema:
            low = min(low, int(math.floor(float(prop_schema["maximum"]))))
        return low
    if prop_type == "number":
        low_f = float(prop_schema.get("minimum", 1.0))
        if "exclusiveMinimum" in prop_schema:
            low_f = max(low_f, float(prop_schema["exclusiveMinimum"]) + 0.5)
        if "maximum" in prop_schema:
            low_f = min(low_f, float(prop_schema["maximum"]))
        return round(low_f, 2)
    if prop_type == "boolean":
        return True
    if prop_type == "array":
        items_schema = prop_schema.get("items")
        elem_schema = items_schema if isinstance(items_schema, dict) else {"type": "string"}
        min_items = max(1, int(prop_schema.get("minItems", 1)))
        return [_synthesize_valid_value(elem_schema) for _ in range(min_items)]
    if prop_type == "object":
        return _synthesize_valid_args(prop_schema)
    return "value"


def _synthesize_valid_args(parameters_schema: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal Draft 2020-12 compliant arguments dict for a candidate tool."""
    props = parameters_schema.get("properties")
    if not isinstance(props, dict) or not props:
        return {}
    req_list = parameters_schema.get("required")
    keys_to_fill = (
        [k for k in req_list if k in props]
        if isinstance(req_list, list) and req_list
        else [sorted(props)[0]]
    )
    args = {k: _synthesize_valid_value(props[k]) for k in keys_to_fill}
    closed = _enforce_closed_object_schemas(parameters_schema)
    if list(Draft202012Validator(closed).iter_errors(args)):
        return {}
    return args


def _render_markdown_fence(calls: list[dict[str, Any]]) -> str:
    pretty = json.dumps(calls, ensure_ascii=False, indent=2, allow_nan=False)
    return f"Here is the tool invocation in JSON format:\n```json\n{pretty}\n```"


def _render_xml_tags(calls: list[dict[str, Any]]) -> str:
    blocks = [
        "<tool_call>\n"
        + json.dumps(
            {"name": c["name"], "arguments": _canonicalize_json_fallback(c["arguments"])},
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n</tool_call>"
        for c in calls
    ]
    return "\n".join(blocks)


def _render_prose_trailing_comma(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return "None of the available tools apply to this request, so I will return: []"
    compact = canonical_serialize_calls(calls)
    with_trailing_comma = compact[:-1] + ",]"
    return (
        "Sure! Here is the function call needed to answer your question:\n"
        f"{with_trailing_comma}\n"
        "Let me know if you need further details."
    )


def _mutate_schema_invalid_type_or_enum(
    expected_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    call_idx: int = 0,
) -> str:
    """Mutate one argument to trigger a realistic strict schema + AST type/enum failure."""
    mutated = copy.deepcopy(expected_calls)
    target_idx = min(call_idx, len(mutated) - 1)
    call = mutated[target_idx]
    tools_by_name = {str(t["name"]): t for t in tools}
    tool = tools_by_name.get(str(call["name"]))
    props = (
        tool["parameters"].get("properties", {})
        if isinstance(tool, dict) and isinstance(tool.get("parameters"), dict)
        else {}
    )

    args = call["arguments"]
    if isinstance(args, dict) and args:
        for key in sorted(args):
            p_schema = props.get(key, {}) if isinstance(props, dict) else {}
            if isinstance(p_schema, dict) and "enum" in p_schema:
                args[key] = "__UNSUPPORTED_ENUM_VARIANT__"
                return canonical_serialize_calls(mutated)
        first_key = sorted(args)[0]
        val = args[first_key]
        if isinstance(val, str):
            args[first_key] = 99999
        else:
            args[first_key] = str(val)
        return canonical_serialize_calls(mutated)

    args["_unexpected_flag"] = 99999
    return canonical_serialize_calls(mutated)


def _mutate_extra_or_missing_schema_error(
    expected_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> str:
    """Inject a closed-schema extra argument (or drop a required key if open schema)."""
    mutated = copy.deepcopy(expected_calls)
    call = mutated[0]
    tools_by_name = {str(t["name"]): t for t in tools}
    tool = tools_by_name.get(str(call["name"]))
    params = tool["parameters"] if isinstance(tool, dict) else {}
    if isinstance(params, dict) and params.get("additionalProperties") is True:
        return _mutate_schema_invalid_type_or_enum(expected_calls, tools, call_idx=0)
    call["arguments"]["_inferred_locale"] = "en-US"
    return canonical_serialize_calls(mutated)


def _mutate_schema_valid_semantic_mismatch(
    expected_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> str:
    """Construct a strict-schema-valid output that fails semantic exact_call_match."""
    mutated = copy.deepcopy(expected_calls)
    call = mutated[0]
    tools_by_name = {str(t["name"]): t for t in tools}
    tool = tools_by_name.get(str(call["name"]))
    if isinstance(tool, dict):
        params = tool["parameters"]
        closed = _enforce_closed_object_schemas(params)
        validator = Draft202012Validator(closed)
        props = params.get("properties", {})
        req_set = set(params.get("required", []))
        args = call["arguments"]

        # Option 1: drop an optional argument that was populated in expected_calls
        for k in sorted(args):
            if k not in req_set:
                cand_args = {ak: av for ak, av in args.items() if ak != k}
                if not list(validator.iter_errors(cand_args)):
                    call["arguments"] = cand_args
                    return canonical_serialize_calls(mutated)

        # Option 2: perturb a string/int/bool/enum value while staying Draft 2020-12 valid
        for k in sorted(args):
            p_schema = props.get(k, {}) if isinstance(props, dict) else {}
            orig = args[k]
            candidates: list[Any] = []
            if (
                isinstance(p_schema, dict)
                and isinstance(p_schema.get("enum"), list)
                and len(p_schema["enum"]) >= 2
            ):
                candidates.extend(v for v in p_schema["enum"] if v != orig)
            elif type(orig) is bool:
                candidates.append(not orig)
            elif type(orig) is int:
                candidates.extend([orig + 1, max(0, orig - 1)])
            elif isinstance(orig, float):
                candidates.append(round(orig + 1.5, 2))
            elif isinstance(orig, str):
                candidates.extend([f"{orig}_alt", "fallback_value"])

            for cand_val in candidates:
                test_args = copy.deepcopy(args)
                test_args[k] = cand_val
                if not list(validator.iter_errors(test_args)):
                    call["arguments"] = test_args
                    return canonical_serialize_calls(mutated)

    # Option 3: pick a sibling tool with valid synthesized arguments
    other_tools = [t for t in tools if t["name"] != call["name"]]
    if other_tools:
        sib = other_tools[0]
        sib_args = _synthesize_valid_args(sib["parameters"])
        closed_sib = _enforce_closed_object_schemas(sib["parameters"])
        if not list(Draft202012Validator(closed_sib).iter_errors(sib_args)):
            return canonical_serialize_calls([{"name": sib["name"], "arguments": sib_args}])

    # Guaranteed fallback: empty array [] is always strict_schema_valid=True and != non-empty gold
    return "[]"


def _pick_wrong_sibling_call(
    expected_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    used_names = {str(c["name"]) for c in expected_calls}
    siblings = [t for t in tools if str(t["name"]) not in used_names]
    chosen = siblings[0] if siblings else tools[0]
    return [
        {"name": str(chosen["name"]), "arguments": _synthesize_valid_args(chosen["parameters"])}
    ]


def _craft_sample_completions(
    sample: dict[str, Any],
    slice_rank: int,
) -> tuple[str, str]:
    """Deterministically craft (base_raw_text, finetuned_raw_text) for a test sample."""
    s_name = str(sample["slice"])
    tools: list[dict[str, Any]] = sample["tools"]
    expected: list[dict[str, Any]] = sample["expected_calls"]
    clean_gold = canonical_serialize_calls(expected)

    if s_name == "single_tool":
        # 12 samples: Base=6 strict, 9 lenient EM; FT=12 strict, 11 EM (rank 11 regressed)
        if slice_rank <= 4:
            return clean_gold, clean_gold
        if slice_rank in (5, 6):
            return _render_markdown_fence(expected), clean_gold
        if slice_rank == 7:
            return _render_xml_tags(expected), clean_gold
        if slice_rank == 8:
            return _render_prose_trailing_comma(expected), clean_gold
        if slice_rank == 9:
            return _mutate_schema_invalid_type_or_enum(expected, tools), clean_gold
        if slice_rank == 10:
            return _mutate_extra_or_missing_schema_error(expected, tools), clean_gold
        # slice_rank == 11 -> Base passes, FT has subtle schema-valid value regression (1 regressed)
        return clean_gold, _mutate_schema_valid_semantic_mismatch(expected, tools)

    if s_name == "multi_tool_selection":
        # 14 samples: Base=6 strict, 8 lenient EM; FT=13 strict, 12 EM (ranks 12,13 both_fail)
        if slice_rank <= 4:
            return clean_gold, clean_gold
        if slice_rank == 5:
            return _render_markdown_fence(expected), clean_gold
        if slice_rank == 6:
            return _render_xml_tags(expected), clean_gold
        if slice_rank == 7:
            return _render_prose_trailing_comma(expected), clean_gold
        if slice_rank == 8:
            sib_call = _pick_wrong_sibling_call(expected, tools)
            sib_raw = canonical_serialize_calls(sib_call)
            _, sib_valid, _ = _validate_strict_mode_a(sib_raw, tools)
            return (sib_raw if sib_valid else "[]"), clean_gold
        if slice_rank in (9, 10):
            return _render_markdown_fence(_pick_wrong_sibling_call(expected, tools)), clean_gold
        if slice_rank == 11:
            return _mutate_extra_or_missing_schema_error(expected, tools), clean_gold
        if slice_rank == 12:
            return (
                _render_xml_tags(_pick_wrong_sibling_call(expected, tools)),
                _mutate_schema_valid_semantic_mismatch(expected, tools),
            )
        # slice_rank == 13
        return (
            "I would need more context about which endpoint you prefer before calling a tool.",
            _mutate_extra_or_missing_schema_error(expected, tools),
        )

    if s_name == "parallel_calls":
        # 12 samples: Base=4 strict, 7 lenient EM; FT=11 strict, 10 EM (ranks 9,10 both_fail)
        if slice_rank <= 2:
            return clean_gold, clean_gold
        if slice_rank == 3:
            # FT emits valid reversed order to exercise Hungarian multiset invariance
            rev_gold = canonical_serialize_calls(list(reversed(expected)))
            return _render_xml_tags(expected), rev_gold
        if slice_rank == 4:
            return _render_xml_tags(expected), clean_gold
        if slice_rank == 5:
            return _render_markdown_fence(expected), clean_gold
        if slice_rank == 6:
            return _render_prose_trailing_comma(expected), clean_gold
        if slice_rank == 7:
            return canonical_serialize_calls(expected[:1]), clean_gold
        if slice_rank == 8:
            return _render_markdown_fence(expected[:1]), clean_gold
        if slice_rank == 9:
            return _render_xml_tags(expected[:1]), canonical_serialize_calls(expected[:1])
        if slice_rank == 10:
            bad = _mutate_schema_invalid_type_or_enum(expected, tools, call_idx=1)
            return bad, bad
        # slice_rank == 11
        return _mutate_extra_or_missing_schema_error(expected, tools), clean_gold

    # abstention (12 samples): FT emits clean [] on all 12 -> 0 args -> arg_micro_f1=None
    if slice_rank <= 2:
        return "[]", "[]"
    if slice_rank == 3:
        return "```json\n[]\n```", "[]"
    if slice_rank == 4:
        return _render_prose_trailing_comma([]), "[]"
    if slice_rank == 5:
        fp_tool = tools[0]
        fp_call = [
            {"name": fp_tool["name"], "arguments": _synthesize_valid_args(fp_tool["parameters"])}
        ]
        fp_raw = canonical_serialize_calls(fp_call)
        _, fp_valid, _ = _validate_strict_mode_a(fp_raw, tools)
        if not fp_valid:
            return "[]", "[]"
        return fp_raw, "[]"
    if slice_rank == 6:
        fp_tool = tools[min(1, len(tools) - 1)]
        fp_call = [
            {"name": fp_tool["name"], "arguments": _synthesize_valid_args(fp_tool["parameters"])}
        ]
        return _render_xml_tags(fp_call), "[]"
    if slice_rank in (7, 8):
        hallucinated = [
            {
                "name": "general_web_search",
                "arguments": {"query": str(sample["user_query"])[:48].strip()},
            }
        ]
        return canonical_serialize_calls(hallucinated), "[]"
    return (
        "I'm sorry, none of the provided tools can answer that question, as the required function "
        "is not available in AVAILABLE_TOOLS.",
        "[]",
    )


def generate_staging_training_metrics(
    *,
    train_sha256: str,
    val_sha256: str,
    train_samples: int = 2500,
    val_samples: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate realistic pre-GPU `TrainingMetrics` (`is_placeholder=True`) for 313 steps."""
    rng = random.Random(seed)  # noqa: S311
    total_steps = 313
    warmup_steps = 16
    peak_lr = 2e-4

    step_numbers = list(range(5, 315, 5)) + [313]
    train_steps: list[dict[str, Any]] = []
    for step in step_numbers:
        epoch = round(min(1.0, step / float(total_steps)), 4)
        if step <= warmup_steps:
            lr = peak_lr * (step / float(warmup_steps))
        else:
            progress = (step - warmup_steps) / float(total_steps - warmup_steps)
            lr = peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))

        # Smooth double-exponential decay (rapid syntax acquisition + gradual semantic refinement)
        fast_term = 0.88 * math.exp(-step / 28.0)
        slow_term = 0.31 * math.exp(-step / 145.0)
        jitter = rng.uniform(-0.014, 0.014)
        loss = max(0.18, round(0.225 + fast_term + slow_term + jitter, 6))
        grad_norm = max(
            0.18,
            round(0.31 + 0.96 * math.exp(-step / 42.0) + rng.uniform(-0.04, 0.05), 6),
        )
        train_steps.append(
            {
                "step": step,
                "epoch": epoch,
                "loss": loss,
                "grad_norm": grad_norm,
                "lr": round(max(0.0, lr), 10),
            }
        )

    eval_checkpoints = [50, 100, 150, 200, 250, 300, 313]
    eval_steps: list[dict[str, Any]] = []
    for step in eval_checkpoints:
        epoch = round(min(1.0, step / float(total_steps)), 4)
        eval_loss = round(
            0.258 + 0.62 * math.exp(-step / 46.0) + 0.21 * math.exp(-step / 170.0),
            6,
        )
        eval_steps.append(
            {
                "step": step,
                "epoch": epoch,
                "eval_loss": eval_loss,
            }
        )

    return {
        "is_placeholder": True,
        "run_id": "toolforge-qwen25-3b-qlora-staging-seed3407",
        "created_at": "2025-04-15T00:00:00Z",
        "base_model": BASE_MODEL_ID,
        "quantized_model_id": QUANTIZED_MODEL_ID,
        "adapter_repo_id": DEFAULT_ADAPTER_REPO,
        "seed": 3407,
        "gpu_name": "Tesla T4 (Pre-GPU Staging Simulation)",
        "compute_dtype": "float16",
        "wall_time_sec": 764.5,
        "peak_train_vram_mb": 4372.82,
        "dataset_stats": {
            "train_samples": int(train_samples),
            "val_samples": int(val_samples),
            "train_sha256": train_sha256,
            "val_sha256": val_sha256,
        },
        "hyperparameters": {
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 8,
            "learning_rate": 0.0002,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "warmup_steps": 16,
            "num_train_epochs": 1.0,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "optim": "adamw_8bit",
            "max_seq_length": 2048,
            "completion_only_loss": True,
        },
        "lora_config": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": list(TARGET_MODULES),
            "trainable_params": 29933568,
            "total_params": 3115872256,
            "trainable_pct": 0.96068,
        },
        "train_steps": train_steps,
        "eval_steps": eval_steps,
    }


def generate_staging_benchmark_report(
    test_samples: list[dict[str, Any]],
    test_set_sha256: str,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic pre-GPU `BenchmarkReport` (`is_placeholder=True`) over test_50."""
    if len(test_samples) != 50:
        raise ValueError(f"Expected exactly 50 test samples, got {len(test_samples)}.")

    rng = random.Random(seed)  # noqa: S311
    seen_per_slice: Counter[str] = Counter()
    samples_evaluated: list[dict[str, Any]] = []

    for sample in test_samples:
        s_name = str(sample["slice"])
        rank = seen_per_slice[s_name]
        seen_per_slice[s_name] += 1

        base_raw, ft_raw = _craft_sample_completions(sample, rank)

        base_tokens = max(2, math.ceil(len(base_raw.encode("utf-8")) / 3.4))
        ft_tokens = max(2, math.ceil(len(ft_raw.encode("utf-8")) / 3.4))
        base_latency = round(68.0 + base_tokens * 6.8 + rng.uniform(-8.0, 14.0), 2)
        ft_latency = round(42.0 + ft_tokens * 5.1 + rng.uniform(-6.0, 10.0), 2)

        base_scored = score_sample_adaptive(
            raw_text=base_raw,
            tools=sample["tools"],
            expected_calls=sample["expected_calls"],
            latency_ms=base_latency,
            generated_tokens=base_tokens,
        )
        ft_scored = score_sample_adaptive(
            raw_text=ft_raw,
            tools=sample["tools"],
            expected_calls=sample["expected_calls"],
            latency_ms=ft_latency,
            generated_tokens=ft_tokens,
        )
        outcome = classify_outcome_adaptive(base_scored, ft_scored)

        samples_evaluated.append(
            {
                "id": str(sample["id"]),
                "slice": s_name,
                "user_query": str(sample["user_query"]),
                "tools": sample["tools"],
                "expected_calls": sample["expected_calls"],
                "base_output": base_scored,
                "finetuned_output": ft_scored,
                "outcome": outcome,
            }
        )

    metadata: dict[str, Any] = {
        "is_placeholder": True,
        "report_version": "1.0.0",
        "evaluated_at": "2025-04-15T00:15:00Z",
        "base_model": BASE_MODEL_ID,
        "quantized_model_id": QUANTIZED_MODEL_ID,
        "adapter_repo": DEFAULT_ADAPTER_REPO,
        "gpu_name": "CPU Staging (Pending Colab Tesla T4 Run)",
        "quantization": "mock-cpu",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 512,
            "warmup_samples": 3,
        },
        "sample_count": 50,
        "test_set_sha256": test_set_sha256,
    }

    report = build_report_adaptive(
        samples_evaluated=samples_evaluated,
        metadata=metadata,
        base_peak_vram_mb=3580.74,
        finetuned_peak_vram_mb=3637.83,
    )
    # Enforce null arg_micro_f1_pct on abstention when 0 args emitted per spec §4.5
    abs_entry = report["by_slice"]["abstention"]
    abs_ft_zero_args = all(
        s["finetuned_output"]["arg_tp"]
        + s["finetuned_output"]["arg_fp"]
        + s["finetuned_output"]["arg_fn"]
        == 0
        for s in samples_evaluated
        if s["slice"] == "abstention"
    )
    if abs_ft_zero_args:
        abs_entry["finetuned"]["arg_micro_f1_pct"] = None
        abs_entry["deltas"]["arg_micro_f1_pct"] = None

    return report


def _validate_artifact_dict(
    instance: dict[str, Any],
    schemas: dict[str, Any],
    registry: Registry,
    def_name: str,
) -> None:
    ref_schema = {
        "$schema": schemas.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$ref": f"{schemas['$id']}#/$defs/{def_name}",
    }
    validator = Draft202012Validator(
        ref_schema,
        registry=registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    validator.validate(instance)


def generate_staging_artifacts(
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    schemas_path: Path | str = DEFAULT_SCHEMAS_PATH,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Read frozen data splits, generate staging telemetry, schema-validate, and write to disk."""
    proc_root = Path(processed_dir)
    out_root = Path(artifacts_dir)
    schema_file = Path(schemas_path)

    test_path = proc_root / "test_50.jsonl"
    manifest_path = proc_root / "manifest.json"
    train_path = proc_root / "train_2500.jsonl"
    val_path = proc_root / "val_150.jsonl"

    if not test_path.exists():
        raise FileNotFoundError(f"Missing frozen held-out split: {test_path}")
    if not schema_file.exists():
        raise FileNotFoundError(f"Missing canonical schema registry: {schema_file}")

    schemas = json.loads(
        schema_file.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_constants,
    )
    Draft202012Validator.check_schema(schemas)
    registry = Registry().with_resource(
        str(schemas["$id"]),
        Resource.from_contents(schemas, default_specification=DRAFT202012),
    )

    test_bytes = test_path.read_bytes()
    test_set_sha256 = hashlib.sha256(test_bytes).hexdigest()
    test_lines = test_bytes.decode("utf-8").splitlines()
    test_samples = [
        json.loads(ln, parse_constant=_reject_nonstandard_constants)
        for ln in test_lines
        if ln.strip()
    ]
    for sample in test_samples:
        _validate_artifact_dict(sample, schemas, registry, "DatasetSample")

    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_constants,
        )
        if "test_set_sha256" in manifest and manifest["test_set_sha256"] != test_set_sha256:
            raise ValueError(
                f"manifest.json test_set_sha256 ({manifest['test_set_sha256']}) != "
                f"test_50.jsonl ({test_set_sha256})."
            )

    if train_path.exists():
        train_bytes = train_path.read_bytes()
        train_sha256 = hashlib.sha256(train_bytes).hexdigest()
        train_count = sum(1 for ln in train_bytes.decode("utf-8").splitlines() if ln.strip())
    elif isinstance(manifest.get("train_sha256"), str):
        train_sha256 = str(manifest["train_sha256"])
        counts_obj = manifest.get("counts", {})
        train_count = int(counts_obj.get("train", 2500)) if isinstance(counts_obj, dict) else 2500
    else:
        train_sha256 = hashlib.sha256(b"toolforge-staging-train-2500").hexdigest()
        train_count = 2500

    if val_path.exists():
        val_bytes = val_path.read_bytes()
        val_sha256 = hashlib.sha256(val_bytes).hexdigest()
        val_count = sum(1 for ln in val_bytes.decode("utf-8").splitlines() if ln.strip())
    elif isinstance(manifest.get("val_sha256"), str):
        val_sha256 = str(manifest["val_sha256"])
        counts_obj = manifest.get("counts", {})
        val_count = int(counts_obj.get("val", 150)) if isinstance(counts_obj, dict) else 150
    else:
        val_sha256 = hashlib.sha256(b"toolforge-staging-val-150").hexdigest()
        val_count = 150

    benchmark_report = generate_staging_benchmark_report(
        test_samples=test_samples,
        test_set_sha256=test_set_sha256,
        seed=seed,
    )
    training_metrics = generate_staging_training_metrics(
        train_sha256=train_sha256,
        val_sha256=val_sha256,
        train_samples=train_count,
        val_samples=val_count,
        seed=seed,
    )

    _validate_artifact_dict(benchmark_report, schemas, registry, "BenchmarkReport")
    _validate_artifact_dict(training_metrics, schemas, registry, "TrainingMetrics")

    out_root.mkdir(parents=True, exist_ok=True)
    report_dest = out_root / "benchmark_report.json"
    metrics_dest = out_root / "training_metrics.json"

    report_dest.write_text(
        json.dumps(benchmark_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    metrics_dest.write_text(
        json.dumps(training_metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return {
        "benchmark_report_path": str(report_dest),
        "training_metrics_path": str(metrics_dest),
        "test_set_sha256": test_set_sha256,
        "train_sha256": train_sha256,
        "val_sha256": val_sha256,
        "base_schema_valid_pct": benchmark_report["summary"]["base"]["schema_valid_pct"],
        "finetuned_schema_valid_pct": benchmark_report["summary"]["finetuned"]["schema_valid_pct"],
        "base_exact_call_match_pct": benchmark_report["summary"]["base"]["exact_call_match_pct"],
        "finetuned_exact_call_match_pct": benchmark_report["summary"]["finetuned"][
            "exact_call_match_pct"
        ],
        "outcomes": benchmark_report["summary"]["outcomes"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for deterministic staging artifact generation."""
    parser = argparse.ArgumentParser(
        description="Generate pre-GPU staging benchmark_report.json and training_metrics.json."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing test_50.jsonl and manifest.json.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Destination directory for benchmark_report.json and training_metrics.json.",
    )
    parser.add_argument(
        "--schemas-path",
        type=Path,
        default=DEFAULT_SCHEMAS_PATH,
        help="Path to Draft 2020-12 schemas.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = generate_staging_artifacts(
            processed_dir=args.processed_dir,
            artifacts_dir=args.artifacts_dir,
            schemas_path=args.schemas_path,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, ValidationError, SchemaError, OSError) as exc:
        print(f"[generate_staging_artifacts] ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        "[generate_staging_artifacts] Generated placeholder staging telemetry: "
        f"Base schema={result['base_schema_valid_pct']}% -> "
        f"FT schema={result['finetuned_schema_valid_pct']}%, "
        f"Base EM={result['base_exact_call_match_pct']}% -> "
        f"FT EM={result['finetuned_exact_call_match_pct']}%, "
        f"outcomes={result['outcomes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
