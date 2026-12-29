"""Upstream Hugging Face dataset parsers & safe AST call conversion for ToolForge."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from toolforge.data.canonicalize import (
    _unwrap_tool_dict,
    build_tool_rename_map,
    canonicalize_sample_tools_and_calls,
)

MAX_PARSE_BYTES = 65_536
_EXTRA_ENGLISH_PUNCT = frozenset("’‘“”–—…•™®©°€£¢±×÷")
_HERMES_TOOLS_BLOCK_RE = re.compile(r"<tools>([\s\S]*?)</tools>")
_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>")


@dataclass(frozen=True)
class RawCandidate:
    """Normalized upstream single-turn candidate record prior to deduplication and splitting."""

    source_dataset: str
    source_row_id: str
    user_query: str
    tools: list[dict[str, Any]]
    expected_calls: list[dict[str, Any]]
    already_canonical: bool = False


def _reject_nonstandard_constants(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {val}")


def is_english_text(text: str, min_ratio: float = 0.90) -> bool:
    """Verify printable ASCII/Latin ratio over non-whitespace characters meets min_ratio."""
    if not isinstance(text, str):
        return False
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return False

    latin_count = 0
    for ch in non_ws:
        code = ord(ch)
        if 33 <= code <= 126 or 0x00A0 <= code <= 0x024F or ch in _EXTRA_ENGLISH_PUNCT:
            latin_count += 1

    return (latin_count / len(non_ws)) >= min_ratio


def rewrite_pythonic_call_identifiers(text: str, rename_map: dict[str, str]) -> str:
    """Rewrite f'{orig_name}(' -> f'{canon_name}(' outside string literals, longest-first [D1]."""
    if not text or not rename_map:
        return text

    ordered_pairs = sorted(
        ((orig, canon) for orig, canon in rename_map.items() if orig),
        key=lambda kv: (-len(kv[0]), kv[0]),
    )
    if not ordered_pairs:
        return text

    n = len(text)
    out: list[str] = []
    i = 0

    while i < n:
        ch = text[i]
        if ch in ("'", '"'):
            # Copy single/double/triple-quoted string literals verbatim with backslash escapes
            if text[i : i + 3] == ch * 3:
                delim = ch * 3
                out.append(delim)
                i += 3
                while i < n:
                    if text[i] == "\\" and i + 1 < n:
                        out.append(text[i : i + 2])
                        i += 2
                        continue
                    if text[i : i + 3] == delim:
                        out.append(delim)
                        i += 3
                        break
                    out.append(text[i])
                    i += 1
                continue

            out.append(ch)
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out.append(text[i : i + 2])
                    i += 2
                    continue
                out.append(text[i])
                if text[i] == ch:
                    i += 1
                    break
                i += 1
            continue

        at_call_boundary = i == 0 or not (
            text[i - 1].isalnum() or text[i - 1] in ("_", "-", ".", "/")
        )
        if at_call_boundary:
            matched = False
            for orig_name, canon_name in ordered_pairs:
                orig_len = len(orig_name)
                if text.startswith(orig_name, i):
                    j = i + orig_len
                    while j < n and text[j] in (" ", "\t"):
                        j += 1
                    if j < n and text[j] == "(":
                        out.append(f"{canon_name}(")
                        i = j + 1
                        matched = True
                        break
            if matched:
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _eval_safe_ast_literal(node: ast.AST, depth: int = 0) -> Any:
    """Evaluate a pure JSON-compatible Python AST value without ever calling eval()."""
    if depth > 16:
        raise ValueError("AST nesting depth limit exceeded.")

    if isinstance(node, ast.Name):
        if node.id == "true":
            return True
        if node.id == "false":
            return False
        if node.id == "null":
            return None
        raise ValueError(f"Disallowed identifier in call argument: {node.id}")

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_safe_ast_literal(elt, depth + 1) for elt in node.elts]

    if isinstance(node, ast.Dict):
        out_dict: dict[str, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                raise ValueError("Dict unpacking (**d) is not allowed.")
            key_val = _eval_safe_ast_literal(k_node, depth + 1)
            if type(key_val) is not str:
                raise ValueError("JSON object keys must be strings.")
            out_dict[key_val] = _eval_safe_ast_literal(v_node, depth + 1)
        return out_dict

    val = ast.literal_eval(node)
    if val is None or type(val) is bool or type(val) is int or type(val) is str:
        return val
    if type(val) is float:
        if not math.isfinite(val):
            raise ValueError("Non-finite float literal rejected.")
        return val
    raise ValueError(f"Unsupported literal type: {type(val).__name__}")


def parse_pythonic_calls(
    text: str,
    rename_map: dict[str, str],
) -> list[dict[str, Any]] | None:
    """Safely parse '[func_a(k=\"v\"), func_b(n=1)]' into ToolCall dicts via ast.parse [D1]."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped or len(stripped.encode("utf-8")) > MAX_PARSE_BYTES:
        return None
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None

    if not rename_map:
        return None

    canon_to_alias: dict[str, str] = {}
    alias_to_canon: dict[str, str] = {}
    for canon_name in sorted(set(rename_map.values())):
        if not canon_name:
            continue
        alias = f"__tf_fn_{len(canon_to_alias)}__"
        canon_to_alias[canon_name] = alias
        alias_to_canon[alias] = canon_name

    if not alias_to_canon:
        return None

    ast_rewrite_map: dict[str, str] = {}
    for orig_name, canon_name in rename_map.items():
        if canon_name in canon_to_alias:
            ast_rewrite_map[canon_name] = canon_to_alias[canon_name]
            if orig_name:
                ast_rewrite_map[orig_name] = canon_to_alias[canon_name]

    rewritten = rewrite_pythonic_call_identifiers(stripped, ast_rewrite_map)

    try:
        tree = ast.parse(rewritten, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    if not isinstance(tree.body, ast.List):
        return None
    if len(tree.body.elts) > 16:
        return None

    parsed_calls: list[dict[str, Any]] = []
    for elt in tree.body.elts:
        if not isinstance(elt, ast.Call):
            return None
        if not isinstance(elt.func, ast.Name) or elt.func.id not in alias_to_canon:
            return None
        if len(elt.args) != 0:
            return None

        arguments: dict[str, Any] = {}
        for kw in elt.keywords:
            if kw.arg is None or kw.arg in arguments:
                return None
            try:
                arguments[kw.arg] = _eval_safe_ast_literal(kw.value)
            except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
                return None

        parsed_calls.append({"name": alias_to_canon[elt.func.id], "arguments": arguments})

    return parsed_calls


def _extract_source_row_id(row: dict[str, Any], prefix: str, row_idx: int) -> str:
    raw_id = row.get("id")
    if raw_id is not None:
        id_str = str(raw_id).strip()
        if id_str:
            return id_str
    return f"{prefix}_{row_idx}"


def _extract_tool_array_from_text(text: str) -> list[dict[str, Any]] | None:
    """Locate a JSON list of tool dicts inside a system prompt using raw_decode."""
    decoder = json.JSONDecoder(parse_constant=_reject_nonstandard_constants)
    marker = "Here is a list of functions"
    marker_pos = text.find(marker)
    search_starts = [marker_pos, 0] if marker_pos >= 0 else [0]

    seen_offsets: set[int] = set()
    for start_pos in search_starts:
        idx = text.find("[", start_pos)
        while idx != -1:
            if idx not in seen_offsets:
                seen_offsets.add(idx)
                try:
                    parsed, _ = decoder.raw_decode(text, idx)
                    if (
                        isinstance(parsed, list)
                        and len(parsed) > 0
                        and all(isinstance(item, dict) for item in parsed)
                    ):
                        return parsed
                except (ValueError, RecursionError):
                    pass
            idx = text.find("[", idx + 1)
    return None


def parse_toolace_row(row: dict[str, Any], row_idx: int) -> RawCandidate | None:
    """Parse a single-turn English tool-call candidate from Team-ACE/ToolACE."""
    if not isinstance(row, dict):
        return None

    system_text = row.get("system")
    if not isinstance(system_text, str):
        system_text = ""
    if system_text and not is_english_text(system_text):
        return None

    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) < 2:
        return None
    turn_user = conversations[0]
    turn_asst = conversations[1]
    if not isinstance(turn_user, dict) or not isinstance(turn_asst, dict):
        return None
    if turn_user.get("from") not in ("user", "human") or turn_asst.get("from") not in (
        "assistant",
        "gpt",
    ):
        return None

    raw_query = turn_user.get("value")
    raw_asst = turn_asst.get("value")
    if not isinstance(raw_query, str) or not isinstance(raw_asst, str):
        return None

    user_query = raw_query.strip()
    if not (1 <= len(user_query) <= 8192) or not is_english_text(user_query):
        return None

    raw_tools: list[dict[str, Any]] | None = None
    explicit_tools = row.get("tools")
    if isinstance(explicit_tools, list) and all(isinstance(x, dict) for x in explicit_tools):
        raw_tools = explicit_tools
    elif isinstance(explicit_tools, str) and explicit_tools.strip():
        try:
            loaded_tools = json.loads(
                explicit_tools, parse_constant=_reject_nonstandard_constants
            )
            if isinstance(loaded_tools, list) and all(isinstance(x, dict) for x in loaded_tools):
                raw_tools = loaded_tools
        except ValueError:
            raw_tools = None

    if not raw_tools:
        raw_tools = _extract_tool_array_from_text(system_text)
    if not raw_tools or not (1 <= len(raw_tools) <= 16):
        return None

    rename_map = build_tool_rename_map(raw_tools)
    if rename_map is None:
        return None

    parsed_calls = parse_pythonic_calls(raw_asst, rename_map)
    # ToolACE abstentions are intentionally discarded per §2.1
    if parsed_calls is None or len(parsed_calls) == 0:
        return None

    canon = canonicalize_sample_tools_and_calls(raw_tools, parsed_calls)
    if canon is None:
        return None
    canon_tools, canon_calls = canon

    return RawCandidate(
        source_dataset="Team-ACE/ToolACE",
        source_row_id=_extract_source_row_id(row, "toolace", row_idx),
        user_query=user_query,
        tools=canon_tools,
        expected_calls=canon_calls,
        already_canonical=True,
    )


def _extract_json_objects_and_arrays(text: str) -> list[dict[str, Any]]:
    """Extract sequential JSON dicts or arrays of dicts via iterative raw_decode."""
    decoder = json.JSONDecoder(parse_constant=_reject_nonstandard_constants)
    results: list[dict[str, Any]] = []
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if ch in ("{", "["):
            try:
                parsed, end_idx = decoder.raw_decode(text, idx)
                if isinstance(parsed, dict):
                    results.append(parsed)
                    idx = end_idx
                    continue
                if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                    results.extend(parsed)
                    idx = end_idx
                    continue
            except (ValueError, RecursionError):
                pass
        idx += 1
    return results


def _assistant_mentions_any_tool(
    assistant_text: str,
    raw_tools: list[dict[str, Any]],
    rename_map: dict[str, str],
) -> bool:
    lowered = assistant_text.lower()
    for orig_name, canon_name in rename_map.items():
        if orig_name.lower() in lowered or canon_name.lower() in lowered:
            return True
    for rt in raw_tools:
        unwrapped = _unwrap_tool_dict(rt)
        if unwrapped is not None:
            raw_name = unwrapped.get("name")
            if isinstance(raw_name, str) and raw_name.strip().lower() in lowered:
                return True
    return False


def _extract_balanced_brace_object(text: str, start: int) -> tuple[str, int] | None:
    """Extract a balanced `{...}` block starting at `start`, respecting `'...'` and `\"...\"`."""
    n = len(text)
    if start >= n or text[start] != "{":
        return None
    depth = 0
    i = start
    while i < n:
        ch = text[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], i + 1
        i += 1
    return None


def _parse_glaive_functioncalls(assistant_turn: str) -> list[dict[str, Any]] | None:
    """Parse one or more '<functioncall> {...}' blocks with 2-stage JSON unwrapping."""
    decoder = json.JSONDecoder(parse_constant=_reject_nonstandard_constants)
    tag = "<functioncall>"
    calls: list[dict[str, Any]] = []
    pos = 0
    n = len(assistant_turn)

    while pos < n:
        while pos < n and assistant_turn[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if not assistant_turn.startswith(tag, pos):
            return None
        pos += len(tag)
        while pos < n and assistant_turn[pos].isspace():
            pos += 1
        # Glaive sometimes wraps the outer object in single quotes or uses single-quoted arguments
        outer_quote = ""
        if pos < n and assistant_turn[pos] == "'" and pos + 1 < n and assistant_turn[pos + 1] == "{":
            outer_quote = "'"
            pos += 1
        if pos >= n or assistant_turn[pos] != "{":
            return None

        call_obj: Any = None
        end_pos = pos
        try:
            call_obj, end_pos = decoder.raw_decode(assistant_turn, pos)
        except (ValueError, RecursionError):
            extracted = _extract_balanced_brace_object(assistant_turn, pos)
            if extracted is None:
                return None
            snippet, end_pos = extracted
            try:
                tree = ast.parse(snippet, mode="eval")
                call_obj = _eval_safe_ast_literal(tree.body)
            except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
                return None

        if outer_quote and end_pos < n and assistant_turn[end_pos] == outer_quote:
            end_pos += 1

        if not isinstance(call_obj, dict):
            return None
        raw_name = call_obj.get("name")
        raw_args = call_obj.get("arguments", {})
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        if isinstance(raw_args, str):
            raw_args_str = raw_args.strip()
            if not raw_args_str:
                raw_args = {}
            else:
                try:
                    raw_args = json.loads(raw_args_str, parse_constant=_reject_nonstandard_constants)
                except ValueError:
                    return None
        if not isinstance(raw_args, dict):
            return None
        calls.append({"name": raw_name, "arguments": raw_args})
        pos = end_pos

    return calls if calls else None


def parse_glaive_row(row: dict[str, Any], row_idx: int) -> RawCandidate | None:
    """Parse a single-turn tool-call or verified abstention row from glaive-function-calling-v2."""
    if not isinstance(row, dict):
        return None
    system_text = row.get("system")
    chat_text = row.get("chat")
    if not isinstance(system_text, str) or not isinstance(chat_text, str):
        return None
    if not is_english_text(system_text):
        return None

    marker = "Use them if required"
    marker_idx = system_text.find(marker)
    if marker_idx == -1:
        return None
    raw_tools = _extract_json_objects_and_arrays(system_text[marker_idx + len(marker) :])
    if not (1 <= len(raw_tools) <= 16):
        return None

    rename_map = build_tool_rename_map(raw_tools)
    if rename_map is None:
        return None

    # Strictly truncate prior to any FUNCTION RESPONSE:
    fn_resp_idx = chat_text.find("FUNCTION RESPONSE:")
    pre_resp = chat_text[:fn_resp_idx] if fn_resp_idx != -1 else chat_text

    user_marker = "USER:"
    asst_marker = "ASSISTANT:"
    user_idx = pre_resp.find(user_marker)
    if user_idx == -1:
        return None
    asst_idx = pre_resp.find(asst_marker, user_idx + len(user_marker))
    if asst_idx == -1:
        return None

    user_segment = pre_resp[user_idx + len(user_marker) : asst_idx]
    if "USER:" in user_segment:
        return None
    user_query = user_segment.replace("<|endoftext|>", "").strip()
    if not (1 <= len(user_query) <= 8192) or not is_english_text(user_query):
        return None

    after_asst = pre_resp[asst_idx + len(asst_marker) :]
    eot_idx = after_asst.find("<|endoftext|>")
    next_user_idx = after_asst.find("USER:")
    cutoffs = [idx for idx in (eot_idx, next_user_idx) if idx != -1]
    first_asst = after_asst[: min(cutoffs)] if cutoffs else after_asst
    first_asst = first_asst.strip()
    if not first_asst:
        return None

    if "<functioncall>" in first_asst:
        raw_calls = _parse_glaive_functioncalls(first_asst)
        if raw_calls is None or len(raw_calls) == 0:
            return None
    else:
        if len(raw_tools) < 3:
            return None
        if "<tool_call>" in first_asst or "```" in first_asst:
            return None
        if _assistant_mentions_any_tool(first_asst, raw_tools, rename_map):
            return None
        raw_calls = []

    canon = canonicalize_sample_tools_and_calls(raw_tools, raw_calls)
    if canon is None:
        return None
    canon_tools, canon_calls = canon

    return RawCandidate(
        source_dataset="glaiveai/glaive-function-calling-v2",
        source_row_id=_extract_source_row_id(row, "glaive", row_idx),
        user_query=user_query,
        tools=canon_tools,
        expected_calls=canon_calls,
        already_canonical=True,
    )


def parse_xlam_irrelevance_row(row: dict[str, Any], row_idx: int) -> RawCandidate | None:
    """Parse a multi-distractor abstention candidate from MadeAgents/xlam-irrelevance-7.5k."""
    if not isinstance(row, dict):
        return None

    raw_query = row.get("query")
    if not isinstance(raw_query, str):
        return None
    user_query = raw_query.strip()
    if not (1 <= len(user_query) <= 8192) or not is_english_text(user_query):
        return None

    raw_tools_field = row.get("tools")
    if isinstance(raw_tools_field, str):
        try:
            raw_tools = json.loads(raw_tools_field, parse_constant=_reject_nonstandard_constants)
        except ValueError:
            return None
    elif isinstance(raw_tools_field, list):
        raw_tools = raw_tools_field
    else:
        return None

    if not isinstance(raw_tools, list) or not (3 <= len(raw_tools) <= 8):
        return None
    if not all(isinstance(t, dict) for t in raw_tools):
        return None

    raw_answers = row.get("answers", [])
    if raw_answers is None or raw_answers == "":
        answers: Any = []
    elif isinstance(raw_answers, str):
        try:
            answers = json.loads(raw_answers, parse_constant=_reject_nonstandard_constants)
        except ValueError:
            return None
    else:
        answers = raw_answers

    if answers != []:
        return None

    canon = canonicalize_sample_tools_and_calls(raw_tools, [])
    if canon is None:
        return None
    canon_tools, canon_calls = canon
    if not (3 <= len(canon_tools) <= 8):
        return None

    return RawCandidate(
        source_dataset="MadeAgents/xlam-irrelevance-7.5k",
        source_row_id=_extract_source_row_id(row, "xlam_irrel", row_idx),
        user_query=user_query,
        tools=canon_tools,
        expected_calls=canon_calls,
        already_canonical=True,
    )


def _extract_hermes_tools(
    row: dict[str, Any],
    system_turn_text: str,
) -> list[dict[str, Any]] | None:
    raw_tools_field = row.get("tools")
    if isinstance(raw_tools_field, list) and len(raw_tools_field) > 0:
        if all(isinstance(t, dict) for t in raw_tools_field):
            return raw_tools_field
    if isinstance(raw_tools_field, str) and raw_tools_field.strip():
        extracted = _extract_json_objects_and_arrays(raw_tools_field)
        if extracted:
            return extracted

    if system_turn_text:
        blocks = _HERMES_TOOLS_BLOCK_RE.findall(system_turn_text)
        if blocks:
            combined: list[dict[str, Any]] = []
            for block in blocks:
                combined.extend(_extract_json_objects_and_arrays(block))
            if combined:
                return combined
        fallback = _extract_json_objects_and_arrays(system_turn_text)
        if fallback:
            return fallback

    return None


def parse_hermes_row(row: dict[str, Any], row_idx: int) -> RawCandidate | None:
    """Parse a single-turn fallback candidate from NousResearch/hermes-function-calling-v1."""
    if not isinstance(row, dict):
        return None

    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) < 2:
        return None

    system_text = ""
    turn_offset = 0
    first_turn = conversations[0]
    if isinstance(first_turn, dict) and first_turn.get("from") == "system":
        sys_val = first_turn.get("value")
        system_text = sys_val if isinstance(sys_val, str) else ""
        turn_offset = 1

    if len(conversations) < turn_offset + 2:
        return None
    user_turn = conversations[turn_offset]
    asst_turn = conversations[turn_offset + 1]
    if not isinstance(user_turn, dict) or not isinstance(asst_turn, dict):
        return None
    if user_turn.get("from") not in ("human", "user"):
        return None
    if asst_turn.get("from") not in ("gpt", "assistant"):
        return None

    raw_query = user_turn.get("value")
    raw_asst = asst_turn.get("value")
    if not isinstance(raw_query, str) or not isinstance(raw_asst, str):
        return None
    user_query = raw_query.strip()
    if not (1 <= len(user_query) <= 8192) or not is_english_text(user_query):
        return None
    if system_text and not is_english_text(system_text):
        return None

    raw_tools = _extract_hermes_tools(row, system_text)
    if not raw_tools or not (1 <= len(raw_tools) <= 16):
        return None

    rename_map = build_tool_rename_map(raw_tools)
    if rename_map is None:
        return None

    asst_stripped = raw_asst.strip()
    if not asst_stripped:
        return None

    xml_blocks = _HERMES_TOOL_CALL_RE.findall(asst_stripped)
    raw_calls: list[dict[str, Any]] = []
    if xml_blocks:
        for block in xml_blocks:
            try:
                call_obj = json.loads(
                    block.strip(), parse_constant=_reject_nonstandard_constants
                )
            except ValueError:
                return None
            if not isinstance(call_obj, dict):
                return None
            c_name = call_obj.get("name")
            c_args = call_obj.get("arguments", {})
            if not isinstance(c_name, str) or not c_name.strip():
                return None
            if isinstance(c_args, str):
                try:
                    c_args = json.loads(c_args, parse_constant=_reject_nonstandard_constants)
                except ValueError:
                    return None
            if not isinstance(c_args, dict):
                return None
            raw_calls.append({"name": c_name, "arguments": c_args})
    else:
        if len(raw_tools) < 3 or "```" in asst_stripped:
            return None
        if _assistant_mentions_any_tool(asst_stripped, raw_tools, rename_map):
            return None

    canon = canonicalize_sample_tools_and_calls(raw_tools, raw_calls)
    if canon is None:
        return None
    canon_tools, canon_calls = canon

    return RawCandidate(
        source_dataset="NousResearch/hermes-function-calling-v1",
        source_row_id=_extract_source_row_id(row, "hermes", row_idx),
        user_query=user_query,
        tools=canon_tools,
        expected_calls=canon_calls,
        already_canonical=True,
    )


__all__ = [
    "RawCandidate",
    "is_english_text",
    "parse_glaive_row",
    "parse_hermes_row",
    "parse_pythonic_calls",
    "parse_toolace_row",
    "parse_xlam_irrelevance_row",
    "rewrite_pythonic_call_identifiers",
]
