"""BFCL-style Dual-Mode AST & Draft 2020-12 JSON Schema Evaluator.

Implements deterministic zero-LLM-judge scoring separating:
- Mode A (Strict Raw Protocol Compliance): unmodified raw JSON array + closed-object
  JSON Schema Draft 2020-12 validation.
- Mode B (Lenient Semantic Tool & Argument Accuracy): upfront string-safe trailing-comma
  cleanup across a 4-stage extraction cascade (raw_json -> markdown_fence ->
  tool_call_xml -> bracket_array), type-aware recursive leaf canonicalization, and
  pure-Python Kuhn-Munkres (Hungarian) 1-to-1 optimal multiset call alignment.
"""

from __future__ import annotations

import collections
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from toolforge.config import (
    FLOAT_TOLERANCE,
    MAX_AST_DEPTH,
    MAX_RAW_OUTPUT_BYTES,
    SLICE_NAMES,
)

MAX_TOOL_CALLS: int = 16

TOOL_NAME_RE: re.Pattern[str] = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
MARKDOWN_FENCE_RE: re.Pattern[str] = re.compile(
    r"```(?:json|javascript|tool_code)?\s*([\s\S]*?)```",
    re.IGNORECASE,
)
TOOL_CALL_XML_RE: re.Pattern[str] = re.compile(
    r"<tool_call>([\s\S]*?)</tool_call>|<functioncall>\s*(\{[\s\S]*?\})(?=\s*(?:<|$))",
    re.IGNORECASE,
)
WHITESPACE_COLLAPSE_RE: re.Pattern[str] = re.compile(r"\s+")

LenientMode = Literal[
    "raw_json",
    "markdown_fence",
    "tool_call_xml",
    "bracket_array",
    "failed",
]
OutcomeType = Literal["fixed", "both_pass", "both_fail", "regressed"]
AstDiffStatus = Literal[
    "match",
    "missing_key",
    "extra_key",
    "value_mismatch",
    "type_mismatch",
    "wrong_tool",
    "missing_call",
    "extra_call",
]


class NonStandardJsonConstantError(ValueError):
    """Raised when non-RFC-8259 constants (NaN, Infinity, -Infinity) appear in JSON."""


def _reject_nonstandard_constants(constant: str) -> NoReturn:
    """Reject NaN, Infinity, and -Infinity during json.loads / JSONDecoder parsing."""
    raise NonStandardJsonConstantError(
        f"Non-standard JSON constant rejected per RFC 8259: {constant}"
    )


def check_payload_guards(
    raw_text: str,
    *,
    max_bytes: int = MAX_RAW_OUTPUT_BYTES,
    max_depth: int = MAX_AST_DEPTH,
) -> tuple[bool, str | None]:
    """Enforce O(N) pre-parse byte cap (64 KiB) and non-recursive nesting depth (<= 16).

    Ignores braces and brackets appearing inside double-quoted JSON string literals
    while tracking backslash escapes, preventing RecursionError on compact bracket bombs.
    """
    if not isinstance(raw_text, str):
        return False, "Model output must be a UTF-8 string."

    byte_length = len(raw_text.encode("utf-8"))
    if byte_length > max_bytes:
        return (
            False,
            f"Payload exceeds maximum byte cap ({byte_length} > {max_bytes} bytes).",
        )

    in_string = False
    escaped = False
    depth = 0
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{" or ch == "[":
                depth += 1
                if depth > max_depth:
                    return (
                        False,
                        f"Payload exceeds maximum AST nesting depth ({depth} > {max_depth}).",
                    )
            elif (ch == "}" or ch == "]") and depth > 0:
                depth -= 1

    return True, None


def strip_trailing_commas_outside_strings(raw_text: str) -> str:
    """Remove trailing commas before '}' or ']' in O(N) without altering string literals."""
    out: list[str] = []
    n = len(raw_text)
    i = 0
    in_string = False
    escaped = False

    while i < n:
        ch = raw_text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and raw_text[j] in " \t\r\n":
                j += 1
            if j < n and raw_text[j] in "}]":
                # Drop trailing comma while preserving intermediate whitespace
                if j > i + 1:
                    out.append(raw_text[i + 1 : j])
                i = j
                continue
            out.append(",")
            if j > i + 1:
                out.append(raw_text[i + 1 : j])
            i = j
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def enforce_closed_object_schemas(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively clone a JSON Schema dict setting additionalProperties: False on objects.

    Preserves explicit ``"additionalProperties": True`` (or sub-schema dicts) if declared
    by the tool definition, while closing all standard object parameter schemas.
    """
    if not isinstance(schema, dict):
        return schema

    cloned: dict[str, Any] = dict(schema)
    schema_type = cloned.get("type")
    is_object = schema_type == "object" or (
        isinstance(schema_type, list) and "object" in schema_type
    ) or ("properties" in cloned and schema_type is None)

    if is_object:
        add_props = cloned.get("additionalProperties")
        if add_props is None or add_props is False:
            cloned["additionalProperties"] = False
        elif isinstance(add_props, dict):
            cloned["additionalProperties"] = enforce_closed_object_schemas(add_props)

    if isinstance(cloned.get("properties"), dict):
        cloned["properties"] = {
            k: enforce_closed_object_schemas(v) if isinstance(v, dict) else v
            for k, v in cloned["properties"].items()
        }

    if isinstance(cloned.get("patternProperties"), dict):
        cloned["patternProperties"] = {
            k: enforce_closed_object_schemas(v) if isinstance(v, dict) else v
            for k, v in cloned["patternProperties"].items()
        }

    items_val = cloned.get("items")
    if isinstance(items_val, dict):
        cloned["items"] = enforce_closed_object_schemas(items_val)
    elif isinstance(items_val, list):
        cloned["items"] = [
            enforce_closed_object_schemas(x) if isinstance(x, dict) else x for x in items_val
        ]

    for list_kw in ("prefixItems", "anyOf", "oneOf", "allOf"):
        kw_val = cloned.get(list_kw)
        if isinstance(kw_val, list):
            cloned[list_kw] = [
                enforce_closed_object_schemas(x) if isinstance(x, dict) else x for x in kw_val
            ]

    for defs_kw in ("$defs", "definitions"):
        defs_val = cloned.get(defs_kw)
        if isinstance(defs_val, dict):
            cloned[defs_kw] = {
                k: enforce_closed_object_schemas(v) if isinstance(v, dict) else v
                for k, v in defs_val.items()
            }

    return cloned


def _validate_calls_schema(
    calls: list[dict[str, Any]],
    tools_by_name: dict[str, dict[str, Any]],
) -> list[str]:
    """Validate extracted tool calls against candidate tool definitions (Draft 2020-12)."""
    errors: list[str] = []
    for idx, call in enumerate(calls):
        name = call["name"]
        tool_def = tools_by_name.get(name)
        if tool_def is None:
            errors.append(f"Hallucinated tool: {name}")
            continue

        raw_params = tool_def.get("parameters", {"type": "object", "properties": {}})
        strict_params = enforce_closed_object_schemas(raw_params)
        try:
            validator = Draft202012Validator(strict_params)
        except SchemaError as exc:
            errors.append(f"$[{idx}] invalid tool schema for '{name}': {exc.message}")
            continue

        iter_errs = sorted(
            validator.iter_errors(call["arguments"]),
            key=lambda e: [str(p) for p in e.absolute_path],
        )
        for err in iter_errs:
            subpath = "".join(
                f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path
            )
            errors.append(f"$[{idx}].arguments{subpath}: {err.message}")

    return errors


@dataclass(frozen=True)
class StrictModeAResult:
    """Mode A strict raw JSON and Draft 2020-12 schema evaluation result."""

    strict_json_valid: bool
    strict_schema_valid: bool
    parsed_calls: list[dict[str, Any]] | None
    schema_errors: list[str]


def validate_strict_mode_a(
    raw_text: str,
    tools: list[dict[str, Any]],
) -> StrictModeAResult:
    """Evaluate unmodified raw_text.strip() under Mode A protocol & schema rules."""
    ok, guard_err = check_payload_guards(raw_text)
    if not ok:
        return StrictModeAResult(
            strict_json_valid=False,
            strict_schema_valid=False,
            parsed_calls=None,
            schema_errors=[guard_err or "Payload guard failed."],
        )

    stripped = raw_text.strip()
    if not stripped:
        return StrictModeAResult(
            strict_json_valid=False,
            strict_schema_valid=False,
            parsed_calls=None,
            schema_errors=["Strict raw JSON parse failed: empty output."],
        )

    try:
        parsed = json.loads(stripped, parse_constant=_reject_nonstandard_constants)
    except (json.JSONDecodeError, ValueError) as exc:
        return StrictModeAResult(
            strict_json_valid=False,
            strict_schema_valid=False,
            parsed_calls=None,
            schema_errors=[f"Strict raw JSON parse failed: {exc}"],
        )

    if not isinstance(parsed, list):
        return StrictModeAResult(
            strict_json_valid=False,
            strict_schema_valid=False,
            parsed_calls=None,
            schema_errors=["Strict Mode A requires a top-level JSON array."],
        )

    if len(parsed) > MAX_TOOL_CALLS:
        return StrictModeAResult(
            strict_json_valid=False,
            strict_schema_valid=False,
            parsed_calls=None,
            schema_errors=[
                f"Strict Mode A exceeds maximum tool call count ({len(parsed)} > {MAX_TOOL_CALLS})."
            ],
        )

    validated_calls: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            return StrictModeAResult(
                strict_json_valid=False,
                strict_schema_valid=False,
                parsed_calls=None,
                schema_errors=[f"$[{idx}] must be a JSON object."],
            )
        if set(item.keys()) != {"name", "arguments"}:
            return StrictModeAResult(
                strict_json_valid=False,
                strict_schema_valid=False,
                parsed_calls=None,
                schema_errors=[
                    f"$[{idx}] must have exact keys {{'name', 'arguments'}}."
                ],
            )
        name_val = item.get("name")
        args_val = item.get("arguments")
        if not isinstance(name_val, str) or len(name_val) == 0 or not TOOL_NAME_RE.match(name_val):
            return StrictModeAResult(
                strict_json_valid=False,
                strict_schema_valid=False,
                parsed_calls=None,
                schema_errors=[f"$[{idx}].name must be a valid non-empty tool identifier."],
            )
        if not isinstance(args_val, dict):
            return StrictModeAResult(
                strict_json_valid=False,
                strict_schema_valid=False,
                parsed_calls=None,
                schema_errors=[f"$[{idx}].arguments must be a JSON object (not stringified)."],
            )
        validated_calls.append({"name": name_val, "arguments": args_val})

    tools_by_name = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
    schema_errors = _validate_calls_schema(validated_calls, tools_by_name)
    strict_schema_valid = len(schema_errors) == 0

    return StrictModeAResult(
        strict_json_valid=True,
        strict_schema_valid=strict_schema_valid,
        parsed_calls=validated_calls,
        schema_errors=schema_errors,
    )


def _normalize_lenient_single_call(candidate: Any) -> dict[str, Any] | None:
    """Normalize a single candidate call object, unwrapping stringified arguments."""
    if not isinstance(candidate, dict):
        return None

    target = candidate
    if (
        set(candidate.keys()) <= {"type", "function"}
        and isinstance(candidate.get("function"), dict)
    ):
        target = candidate["function"]

    if set(target.keys()) != {"name", "arguments"}:
        return None

    name = target.get("name")
    if not isinstance(name, str) or not TOOL_NAME_RE.match(name):
        return None

    args = target.get("arguments")
    if isinstance(args, str):
        ok, _ = check_payload_guards(args)
        if not ok:
            return None
        cleaned_inner = strip_trailing_commas_outside_strings(args)
        try:
            args = json.loads(cleaned_inner, parse_constant=_reject_nonstandard_constants)
        except (json.JSONDecodeError, ValueError):
            return None
        ok_unwrapped, _ = check_payload_guards(json.dumps(args, ensure_ascii=False))
        if not ok_unwrapped:
            return None

    if not isinstance(args, dict):
        return None

    return {"name": name, "arguments": args}


def _normalize_lenient_payload(parsed: Any) -> list[dict[str, Any]] | None:
    """Normalize a parsed JSON list or single call dict into a bounded list of ToolCalls."""
    if isinstance(parsed, dict):
        single = _normalize_lenient_single_call(parsed)
        return [single] if single is not None else None

    if isinstance(parsed, list):
        if len(parsed) > MAX_TOOL_CALLS:
            return None
        if len(parsed) == 0:
            return []
        normalized: list[dict[str, Any]] = []
        for elem in parsed:
            call = _normalize_lenient_single_call(elem)
            if call is None:
                return None
            normalized.append(call)
        return normalized

    return None


def extract_lenient_calls(raw_text: str) -> tuple[list[dict[str, Any]] | None, LenientMode]:
    """Deterministic 4-stage Mode B extraction cascade.

    Enforces byte/depth guardrails and computes ``cleaned_all`` once up front [D3] so
    trailing-comma removal applies uniformly across all 4 stages without touching
    commas inside quoted string literals. Never invokes ``eval()`` or ``exec()``.
    """
    ok, _ = check_payload_guards(raw_text)
    if not ok:
        return None, "failed"

    cleaned_all = strip_trailing_commas_outside_strings(raw_text)
    stripped_all = cleaned_all.strip()
    if not stripped_all:
        return None, "failed"

    # Stage 1: raw_json
    try:
        parsed_s1 = json.loads(stripped_all, parse_constant=_reject_nonstandard_constants)
        norm_s1 = _normalize_lenient_payload(parsed_s1)
        if norm_s1 is not None:
            return norm_s1, "raw_json"
    except NonStandardJsonConstantError:
        return None, "failed"
    except (json.JSONDecodeError, ValueError):
        pass

    # Stage 2: markdown_fence
    for fence_match in MARKDOWN_FENCE_RE.finditer(cleaned_all):
        fence_body = fence_match.group(1).strip()
        if not fence_body:
            continue
        try:
            parsed_s2 = json.loads(fence_body, parse_constant=_reject_nonstandard_constants)
        except NonStandardJsonConstantError:
            return None, "failed"
        except (json.JSONDecodeError, ValueError):
            continue
        norm_s2 = _normalize_lenient_payload(parsed_s2)
        if norm_s2 is not None:
            return norm_s2, "markdown_fence"

    # Stage 3: tool_call_xml (<tool_call>...</tool_call> or <functioncall> {...})
    xml_matches = list(TOOL_CALL_XML_RE.finditer(cleaned_all))
    if xml_matches:
        xml_calls: list[dict[str, Any]] = []
        xml_ok = True
        for xml_match in xml_matches:
            body = (xml_match.group(1) or xml_match.group(2) or "").strip()
            if not body:
                xml_ok = False
                break
            try:
                parsed_xml = json.loads(body, parse_constant=_reject_nonstandard_constants)
            except NonStandardJsonConstantError:
                return None, "failed"
            except (json.JSONDecodeError, ValueError):
                xml_ok = False
                break
            norm_xml = _normalize_lenient_payload(parsed_xml)
            if norm_xml is None:
                xml_ok = False
                break
            xml_calls.extend(norm_xml)
        if xml_ok and 0 < len(xml_calls) <= MAX_TOOL_CALLS:
            return xml_calls, "tool_call_xml"

    # Stage 4: bracket_array (embedded JSON array/object inside conversational prose)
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

        if ch in ("[", "{"):
            try:
                parsed_s4, _end = decoder.raw_decode(cleaned_all, idx)
            except NonStandardJsonConstantError:
                return None, "failed"
            except (json.JSONDecodeError, ValueError):
                continue
            norm_s4 = _normalize_lenient_payload(parsed_s4)
            if norm_s4 is not None:
                return norm_s4, "bracket_array"

    return None, "failed"


@dataclass(frozen=True)
class CanonicalLeaf:
    """Typed, canonicalized leaf representation for recursive AST comparison."""

    path: str
    leaf_type: str
    norm_value: Any
    raw_value: Any


def _schema_requires_strict_integer(prop_schema: dict[str, Any] | None) -> bool:
    """Return True if the property schema explicitly mandates JSON 'integer' (not 'number')."""
    if not isinstance(prop_schema, dict):
        return False
    schema_type = prop_schema.get("type")
    if schema_type == "integer":
        return True
    if isinstance(schema_type, list):
        return "integer" in schema_type and "number" not in schema_type
    return False


def _schema_has_enum(prop_schema: dict[str, Any] | None) -> bool:
    """Return True if the property schema constrains values via an 'enum' list."""
    return isinstance(prop_schema, dict) and isinstance(prop_schema.get("enum"), list)


def normalize_leaf_value(
    val: Any,
    prop_schema: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    """Canonicalize a primitive JSON value with strict bool/int/float/enum awareness."""
    # CRITICAL [TC-11]: Check bool strictly before int because isinstance(True, int) is True!
    if type(val) is bool:
        return ("bool", val)

    if val is None:
        return ("null", None)

    if isinstance(val, (int, float)) and type(val) is not bool:
        if _schema_requires_strict_integer(prop_schema):
            if type(val) is int:
                return ("int", val)
            return ("float", float(val))
        return ("num", float(val))

    if type(val) is str:
        stripped = val.strip()
        if _schema_has_enum(prop_schema):
            return ("str", stripped)
        return ("str", WHITESPACE_COLLAPSE_RE.sub(" ", stripped))

    return (type(val).__name__, str(val))  # pragma: no cover


def flatten_call_leaves(
    arguments: dict[str, Any],
    parameters_schema: dict[str, Any] | None = None,
) -> dict[str, CanonicalLeaf]:
    """Flatten nested call arguments into path-indexed CanonicalLeaf nodes."""
    if len(arguments) == 0:
        return {
            "$": CanonicalLeaf(
                path="$",
                leaf_type="zero_args",
                norm_value="__zero_args__",
                raw_value={},
            )
        }

    leaves: dict[str, CanonicalLeaf] = {}

    def _walk(node: Any, path: str, sub_schema: dict[str, Any] | None) -> None:
        if type(node) is dict:
            if len(node) == 0:
                leaves[path] = CanonicalLeaf(
                    path=path,
                    leaf_type="empty_dict",
                    norm_value="{}",
                    raw_value={},
                )
                return
            props = (
                sub_schema.get("properties")
                if isinstance(sub_schema, dict) and isinstance(sub_schema.get("properties"), dict)
                else {}
            )
            add_props = sub_schema.get("additionalProperties") if isinstance(sub_schema, dict) else None
            for key in sorted(node.keys()):
                child_schema: dict[str, Any] | None = None
                if isinstance(props, dict) and isinstance(props.get(key), dict):
                    child_schema = props[key]
                elif isinstance(add_props, dict):
                    child_schema = add_props
                _walk(node[key], f"{path}.{key}", child_schema)
            return

        if type(node) is list:
            if len(node) == 0:
                leaves[path] = CanonicalLeaf(
                    path=path,
                    leaf_type="empty_list",
                    norm_value="[]",
                    raw_value=[],
                )
                return
            prefix_items = (
                sub_schema.get("prefixItems")
                if isinstance(sub_schema, dict) and isinstance(sub_schema.get("prefixItems"), list)
                else None
            )
            items_schema = (
                sub_schema.get("items")
                if isinstance(sub_schema, dict) and isinstance(sub_schema.get("items"), dict)
                else None
            )
            for idx, elem in enumerate(node):
                elem_schema: dict[str, Any] | None = items_schema
                if prefix_items is not None and idx < len(prefix_items):
                    cand_s = prefix_items[idx]
                    if isinstance(cand_s, dict):
                        elem_schema = cand_s
                _walk(elem, f"{path}[{idx}]", elem_schema)
            return

        leaf_type, norm_val = normalize_leaf_value(node, sub_schema)
        leaves[path] = CanonicalLeaf(
            path=path,
            leaf_type=leaf_type,
            norm_value=norm_val,
            raw_value=node,
        )

    _walk(arguments, "$", parameters_schema)
    return leaves


def leaves_match(expected_leaf: CanonicalLeaf, actual_leaf: CanonicalLeaf) -> bool:
    """Compare two CanonicalLeaf instances at the same JSON path."""
    if expected_leaf.leaf_type != actual_leaf.leaf_type:
        return False
    if expected_leaf.leaf_type == "num":
        return math.isclose(
            float(expected_leaf.norm_value),
            float(actual_leaf.norm_value),
            rel_tol=FLOAT_TOLERANCE,
            abs_tol=FLOAT_TOLERANCE,
        )
    return bool(expected_leaf.norm_value == actual_leaf.norm_value)


def hungarian_max_weight_matching(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Pure-Python O(n^3) Kuhn-Munkres maximum-weight 1-to-1 bipartite matching.

    Retains only pairs with strictly positive weight (same tool name).
    """
    m = len(weights)
    if m == 0:
        return []
    k = len(weights[0])
    if k == 0:
        return []

    n = max(m, k)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    w = weights[i0 - 1][j - 1] if (i0 - 1 < m and j - 1 < k) else 0.0
                    cur = -w - u[i0] - v[j]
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

    matched_pairs: list[tuple[int, int]] = []
    for j in range(1, k + 1):
        i = p[j]
        if 1 <= i <= m and weights[i - 1][j - 1] > 0.0:
            matched_pairs.append((i - 1, j - 1))

    matched_pairs.sort()
    return matched_pairs


def _is_ancestor_path(parent_path: str, child_path: str) -> bool:
    """Return True if parent_path is a structural container prefix of child_path."""
    if parent_path == "$":
        return False
    return child_path.startswith(f"{parent_path}.") or child_path.startswith(f"{parent_path}[")


def _diff_matched_call_pair(
    call_index: int,
    tool_name: str,
    e_leaves: dict[str, CanonicalLeaf],
    p_leaves: dict[str, CanonicalLeaf],
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Compute (tp, fp, fn, ast_diffs) for a single aligned (expected, predicted) call pair."""
    e_paths = set(e_leaves.keys())
    p_paths = set(p_leaves.keys())
    shared_paths = sorted(e_paths & p_paths)
    only_e_paths = sorted(e_paths - p_paths)
    only_p_paths = sorted(p_paths - e_paths)

    tp = 0
    fp = 0
    fn = 0
    diffs: list[dict[str, Any]] = []

    for path in shared_paths:
        e_leaf = e_leaves[path]
        p_leaf = p_leaves[path]
        if leaves_match(e_leaf, p_leaf):
            tp += 1
            diffs.append(
                {
                    "call_index": call_index,
                    "tool_name": tool_name,
                    "path": path,
                    "status": "match",
                    "expected": e_leaf.raw_value,
                    "actual": p_leaf.raw_value,
                }
            )
        else:
            fp += 1
            fn += 1
            mismatch_status: AstDiffStatus = (
                "type_mismatch"
                if e_leaf.leaf_type != p_leaf.leaf_type
                else "value_mismatch"
            )
            diffs.append(
                {
                    "call_index": call_index,
                    "tool_name": tool_name,
                    "path": path,
                    "status": mismatch_status,
                    "expected": e_leaf.raw_value,
                    "actual": p_leaf.raw_value,
                }
            )

    fn += len(only_e_paths)
    fp += len(only_p_paths)

    # Detect scalar-vs-container shape collisions (e.g., $.metrics string vs $.metrics[0] array)
    consumed_e: set[str] = set()
    consumed_p: set[str] = set()
    for p_path in only_p_paths:
        descendants = [ep for ep in only_e_paths if _is_ancestor_path(p_path, ep)]
        if descendants and p_path != "$":
            consumed_p.add(p_path)
            consumed_e.update(descendants)
            diffs.append(
                {
                    "call_index": call_index,
                    "tool_name": tool_name,
                    "path": p_path,
                    "status": "type_mismatch",
                    "expected": [e_leaves[ep].raw_value for ep in descendants],
                    "actual": p_leaves[p_path].raw_value,
                }
            )

    for e_path in only_e_paths:
        if e_path in consumed_e:
            continue
        descendants = [pp for pp in only_p_paths if _is_ancestor_path(e_path, pp)]
        if descendants and e_path != "$":
            consumed_e.add(e_path)
            consumed_p.update(descendants)
            diffs.append(
                {
                    "call_index": call_index,
                    "tool_name": tool_name,
                    "path": e_path,
                    "status": "type_mismatch",
                    "expected": e_leaves[e_path].raw_value,
                    "actual": [p_leaves[pp].raw_value for pp in descendants],
                }
            )

    for e_path in only_e_paths:
        if e_path in consumed_e:
            continue
        if e_path == "$" and e_leaves[e_path].leaf_type == "zero_args":
            continue
        diffs.append(
            {
                "call_index": call_index,
                "tool_name": tool_name,
                "path": e_path,
                "status": "missing_key",
                "expected": e_leaves[e_path].raw_value,
                "actual": None,
            }
        )

    for p_path in only_p_paths:
        if p_path in consumed_p:
            continue
        if p_path == "$" and p_leaves[p_path].leaf_type == "zero_args":
            continue
        diffs.append(
            {
                "call_index": call_index,
                "tool_name": tool_name,
                "path": p_path,
                "status": "extra_key",
                "expected": None,
                "actual": p_leaves[p_path].raw_value,
            }
        )

    return tp, fp, fn, diffs


def align_and_score_calls(
    expected_calls: list[dict[str, Any]],
    predicted_calls: list[dict[str, Any]] | None,
    tools: list[dict[str, Any]],
    *,
    raw_text_preview: str = "",
) -> dict[str, Any]:
    """Perform Hungarian 1-to-1 multiset alignment and compute TP, FP, FN, F1, and ast_diff."""
    tools_by_name = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
    m = len(expected_calls)

    expected_leaf_maps: list[dict[str, CanonicalLeaf]] = [
        flatten_call_leaves(
            c["arguments"],
            tools_by_name.get(c["name"], {}).get("parameters"),
        )
        for c in expected_calls
    ]

    # Case 1: Mode B extraction failed completely (predicted_calls is None)
    if predicted_calls is None:
        fn_total = sum(len(lmap) for lmap in expected_leaf_maps)
        fp_total = 1 if m == 0 else 0
        failed_diffs: list[dict[str, Any]] = []
        if m == 0:
            failed_diffs.append(
                {
                    "call_index": 0,
                    "tool_name": "(unparsed)",
                    "path": "$",
                    "status": "extra_call",
                    "expected": [],
                    "actual": raw_text_preview[:200],
                }
            )
        else:
            for idx, exp_call in enumerate(expected_calls):
                failed_diffs.append(
                    {
                        "call_index": idx,
                        "tool_name": exp_call["name"],
                        "path": "$",
                        "status": "missing_call",
                        "expected": exp_call,
                        "actual": None,
                    }
                )
        return {
            "tool_selection_match": False,
            "arg_tp": 0,
            "arg_fp": fp_total,
            "arg_fn": fn_total,
            "arg_f1_pct": 0.0,
            "exact_call_match": False,
            "ast_diff": failed_diffs,
        }

    k = len(predicted_calls)

    # Case 2: True Abstention (m == 0 and k == 0)
    if m == 0 and k == 0:
        return {
            "tool_selection_match": True,
            "arg_tp": 0,
            "arg_fp": 0,
            "arg_fn": 0,
            "arg_f1_pct": 100.0,
            "exact_call_match": True,
            "ast_diff": [
                {
                    "call_index": 0,
                    "tool_name": "(abstention)",
                    "path": "$",
                    "status": "match",
                    "expected": [],
                    "actual": [],
                }
            ],
        }

    # Case 3: General Multiset Call Alignment (m + k > 0)
    predicted_leaf_maps: list[dict[str, CanonicalLeaf]] = [
        flatten_call_leaves(
            c["arguments"],
            tools_by_name.get(c["name"], {}).get("parameters"),
        )
        for c in predicted_calls
    ]

    exp_counter = collections.Counter(c["name"] for c in expected_calls)
    pred_counter = collections.Counter(c["name"] for c in predicted_calls)
    tool_selection_match = (m == k) and (exp_counter == pred_counter) and (m > 0 or k == 0)

    # Build similarity matrix S_{i, j}
    weights: list[list[float]] = []
    for i in range(m):
        row: list[float] = []
        e_name = expected_calls[i]["name"]
        e_lmap = expected_leaf_maps[i]
        for j in range(k):
            p_name = predicted_calls[j]["name"]
            if e_name != p_name:
                row.append(0.0)
                continue
            p_lmap = predicted_leaf_maps[j]
            inter = sum(
                1
                for path in (e_lmap.keys() & p_lmap.keys())
                if leaves_match(e_lmap[path], p_lmap[path])
            )
            union = len(e_lmap) + len(p_lmap) - inter
            jaccard = (inter / union) if union > 0 else 1.0
            exact_bonus = 1000.0 if (inter == len(e_lmap) == len(p_lmap)) else 0.0
            # +1.0 ensures same-tool pairs always match even if all leaf values mismatched
            row.append(1.0 + exact_bonus + jaccard)
        weights.append(row)

    matched_pairs = hungarian_max_weight_matching(weights)
    matched_e = {i for i, _ in matched_pairs}
    matched_p = {j for _, j in matched_pairs}

    tp = 0
    fp = 0
    fn = 0
    all_diffs: list[dict[str, Any]] = []

    for i, j in matched_pairs:
        pair_tp, pair_fp, pair_fn, pair_diffs = _diff_matched_call_pair(
            call_index=j,
            tool_name=expected_calls[i]["name"],
            e_leaves=expected_leaf_maps[i],
            p_leaves=predicted_leaf_maps[j],
        )
        tp += pair_tp
        fp += pair_fp
        fn += pair_fn
        all_diffs.extend(pair_diffs)

    unmatched_e = [i for i in range(m) if i not in matched_e]
    unmatched_p = [j for j in range(k) if j not in matched_p]

    for i in unmatched_e:
        fn += len(expected_leaf_maps[i])
    for j in unmatched_p:
        fp += len(predicted_leaf_maps[j])

    # Pair unmatched expected & predicted calls 1-to-1 as wrong_tool substitutions (e.g. TC-19)
    paired_substitutions = min(len(unmatched_e), len(unmatched_p))
    for sub_idx in range(paired_substitutions):
        e_idx = unmatched_e[sub_idx]
        p_idx = unmatched_p[sub_idx]
        all_diffs.append(
            {
                "call_index": p_idx,
                "tool_name": predicted_calls[p_idx]["name"],
                "path": "$",
                "status": "wrong_tool",
                "expected": expected_calls[e_idx]["name"],
                "actual": predicted_calls[p_idx]["name"],
            }
        )

    # Remaining unmatched expected calls -> missing_call (e.g. TC-04)
    for e_idx in unmatched_e[paired_substitutions:]:
        all_diffs.append(
            {
                "call_index": e_idx,
                "tool_name": expected_calls[e_idx]["name"],
                "path": "$",
                "status": "missing_call",
                "expected": expected_calls[e_idx],
                "actual": None,
            }
        )

    # Remaining unmatched predicted calls -> wrong_tool if hallucinated (TC-18), else extra_call (TC-21)
    for p_idx in unmatched_p[paired_substitutions:]:
        p_name = predicted_calls[p_idx]["name"]
        if p_name not in tools_by_name:
            all_diffs.append(
                {
                    "call_index": p_idx,
                    "tool_name": p_name,
                    "path": "$",
                    "status": "wrong_tool",
                    "expected": "[]" if m == 0 else None,
                    "actual": p_name,
                }
            )
        else:
            all_diffs.append(
                {
                    "call_index": p_idx,
                    "tool_name": p_name,
                    "path": "$",
                    "status": "extra_call",
                    "expected": [] if m == 0 else None,
                    "actual": predicted_calls[p_idx],
                }
            )

    # Sort mismatches ahead of match rows so ast_diff[0] is always the primary failure diagnostic
    all_diffs.sort(
        key=lambda d: (1 if d["status"] == "match" else 0, int(d["call_index"]), str(d["path"]))
    )

    denom = 2 * tp + fp + fn
    arg_f1_pct = round((100.0 * 2 * tp) / denom, 2) if denom > 0 else 0.0
    exact_call_match = (
        (m == k) and (len(matched_pairs) == m) and (fp == 0) and (fn == 0)
    )

    return {
        "tool_selection_match": tool_selection_match,
        "arg_tp": tp,
        "arg_fp": fp,
        "arg_fn": fn,
        "arg_f1_pct": arg_f1_pct,
        "exact_call_match": exact_call_match,
        "ast_diff": all_diffs,
    }


def score_sample_output(
    raw_text: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
    latency_ms: float = 0.0,
    generated_tokens: int = 0,
) -> dict[str, Any]:
    """Score a single benchmark sample output under Mode A + Mode B (ModelSampleOutput)."""
    mode_a = validate_strict_mode_a(raw_text, tools)
    extracted_calls, extraction_mode = extract_lenient_calls(raw_text)

    schema_errors = list(mode_a.schema_errors)
    if not mode_a.strict_json_valid and extracted_calls is not None:
        tools_by_name = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
        lenient_schema_errs = _validate_calls_schema(extracted_calls, tools_by_name)
        for err in lenient_schema_errs:
            if err not in schema_errors:
                schema_errors.append(err)

    alignment = align_and_score_calls(
        expected_calls=expected_calls,
        predicted_calls=extracted_calls,
        tools=tools,
        raw_text_preview=raw_text if isinstance(raw_text, str) else "",
    )

    safe_latency = (
        round(max(0.0, float(latency_ms)), 2) if math.isfinite(float(latency_ms)) else 0.0
    )
    safe_tokens = max(0, int(generated_tokens))

    return {
        "raw_text": raw_text if isinstance(raw_text, str) else str(raw_text),
        "strict_json_valid": mode_a.strict_json_valid,
        "strict_schema_valid": mode_a.strict_schema_valid,
        "lenient_extracted_calls": extracted_calls,
        "lenient_extraction_mode": extraction_mode,
        "schema_errors": schema_errors,
        "tool_selection_match": alignment["tool_selection_match"],
        "arg_tp": alignment["arg_tp"],
        "arg_fp": alignment["arg_fp"],
        "arg_fn": alignment["arg_fn"],
        "arg_f1_pct": alignment["arg_f1_pct"],
        "exact_call_match": alignment["exact_call_match"],
        "ast_diff": alignment["ast_diff"],
        "latency_ms": safe_latency,
        "generated_tokens": safe_tokens,
    }


def score_live_output(
    raw_text: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]] | None = None,
    latency_ms: float = 0.0,
    generated_tokens: int = 0,
) -> dict[str, Any]:
    """Score a live FastAPI playground generation (LiveModelOutput).

    When ``expected_calls`` is ``None`` (ad-hoc custom user prompt), ground-truth
    comparison fields (``tool_selection_match``, ``arg_f1_pct``, ``exact_call_match``,
    ``ast_diff``) are returned as ``None``.
    """
    if expected_calls is not None:
        scored = score_sample_output(
            raw_text=raw_text,
            tools=tools,
            expected_calls=expected_calls,
            latency_ms=latency_ms,
            generated_tokens=generated_tokens,
        )
        return {
            "raw_text": scored["raw_text"],
            "strict_json_valid": scored["strict_json_valid"],
            "strict_schema_valid": scored["strict_schema_valid"],
            "lenient_extracted_calls": scored["lenient_extracted_calls"],
            "lenient_extraction_mode": scored["lenient_extraction_mode"],
            "schema_errors": scored["schema_errors"],
            "tool_selection_match": scored["tool_selection_match"],
            "arg_f1_pct": scored["arg_f1_pct"],
            "exact_call_match": scored["exact_call_match"],
            "ast_diff": scored["ast_diff"],
            "latency_ms": scored["latency_ms"],
            "generated_tokens": scored["generated_tokens"],
        }

    mode_a = validate_strict_mode_a(raw_text, tools)
    extracted_calls, extraction_mode = extract_lenient_calls(raw_text)

    schema_errors = list(mode_a.schema_errors)
    if not mode_a.strict_json_valid and extracted_calls is not None:
        tools_by_name = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
        for err in _validate_calls_schema(extracted_calls, tools_by_name):
            if err not in schema_errors:
                schema_errors.append(err)

    safe_latency = (
        round(max(0.0, float(latency_ms)), 2) if math.isfinite(float(latency_ms)) else 0.0
    )
    safe_tokens = max(0, int(generated_tokens))

    return {
        "raw_text": raw_text if isinstance(raw_text, str) else str(raw_text),
        "strict_json_valid": mode_a.strict_json_valid,
        "strict_schema_valid": mode_a.strict_schema_valid,
        "lenient_extracted_calls": extracted_calls,
        "lenient_extraction_mode": extraction_mode,
        "schema_errors": schema_errors,
        "tool_selection_match": None,
        "arg_f1_pct": None,
        "exact_call_match": None,
        "ast_diff": None,
        "latency_ms": safe_latency,
        "generated_tokens": safe_tokens,
    }


def classify_outcome(
    base_output: dict[str, Any],
    finetuned_output: dict[str, Any],
) -> OutcomeType:
    """Classify sample-level Base -> Fine-Tuned transition under strict_schema + exact_match."""
    base_pass = bool(
        base_output.get("strict_schema_valid") and base_output.get("exact_call_match")
    )
    ft_pass = bool(
        finetuned_output.get("strict_schema_valid") and finetuned_output.get("exact_call_match")
    )
    if not base_pass and ft_pass:
        return "fixed"
    if base_pass and ft_pass:
        return "both_pass"
    if not base_pass and not ft_pass:
        return "both_fail"
    return "regressed"


def compute_percentile(values: list[float], pct: float) -> float:
    """Deterministic linear-interpolated percentile rounded to 2 decimal places."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    weight = rank - lo
    interpolated = ordered[lo] * (1.0 - weight) + ordered[hi] * weight
    return round(interpolated, 2)


def _compute_micro_prf(outputs: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Compute corpus/slice Argument Micro-Precision, Micro-Recall, and Micro-F1 (%)."""
    sum_tp = sum(int(o["arg_tp"]) for o in outputs)
    sum_fp = sum(int(o["arg_fp"]) for o in outputs)
    sum_fn = sum(int(o["arg_fn"]) for o in outputs)

    p_micro = sum_tp / max(1, sum_tp + sum_fp)
    r_micro = sum_tp / max(1, sum_tp + sum_fn)
    if p_micro + r_micro == 0.0:
        f1_pct = 0.0
    else:
        f1_pct = round(100.0 * (2.0 * p_micro * r_micro) / (p_micro + r_micro), 2)

    return round(100.0 * p_micro, 2), round(100.0 * r_micro, 2), f1_pct


def _compute_outcome_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    """Tally 4-way outcome transitions across a sample list."""
    counts = {"fixed": 0, "both_pass": 0, "both_fail": 0, "regressed": 0}
    for s in samples:
        outcome = s.get("outcome") or classify_outcome(s["base_output"], s["finetuned_output"])
        counts[str(outcome)] += 1
    return counts


def _compute_summary_aggregate(
    samples: list[dict[str, Any]],
    model_key: Literal["base_output", "finetuned_output"],
    peak_vram_mb: float,
) -> dict[str, Any]:
    """Compute top-level MetricAggregate across all benchmark samples."""
    n = len(samples)
    if n == 0:
        raise ValueError("Cannot build BenchmarkReport summary on an empty sample list.")

    outputs = [s[model_key] for s in samples]
    call_outputs = [s[model_key] for s in samples if s["slice"] != "abstention"]
    abs_outputs = [s[model_key] for s in samples if s["slice"] == "abstention"]

    strict_json_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["strict_json_valid"]) / n, 2
    )
    schema_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["strict_schema_valid"]) / n, 2
    )
    strict_exact_call_match_pct = round(
        100.0
        * sum(1 for o in outputs if o["strict_schema_valid"] and o["exact_call_match"])
        / n,
        2,
    )
    lenient_parse_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["lenient_extracted_calls"] is not None) / n, 2
    )
    tool_selection_acc_pct = round(
        100.0 * sum(1 for o in outputs if o["tool_selection_match"]) / n, 2
    )
    exact_call_match_pct = round(
        100.0 * sum(1 for o in outputs if o["exact_call_match"]) / n, 2
    )

    arg_p_pct, arg_r_pct, arg_f1_pct = _compute_micro_prf(call_outputs)

    if abs_outputs:
        abstention_acc_pct = round(
            100.0
            * sum(1 for o in abs_outputs if o["lenient_extracted_calls"] == [])
            / len(abs_outputs),
            2,
        )
    else:
        abstention_acc_pct = 0.0

    latencies = [float(o["latency_ms"]) for o in outputs]
    latency_p50_ms = compute_percentile(latencies, 50.0)
    latency_p95_ms = compute_percentile(latencies, 95.0)

    total_tokens = sum(int(o["generated_tokens"]) for o in outputs)
    total_sec = sum(float(o["latency_ms"]) / 1000.0 for o in outputs)
    tokens_per_sec = round(total_tokens / total_sec, 2) if total_sec > 0.0 else 0.0

    return {
        "strict_json_valid_pct": strict_json_valid_pct,
        "schema_valid_pct": schema_valid_pct,
        "strict_exact_call_match_pct": strict_exact_call_match_pct,
        "lenient_parse_valid_pct": lenient_parse_valid_pct,
        "tool_selection_acc_pct": tool_selection_acc_pct,
        "arg_micro_precision_pct": arg_p_pct,
        "arg_micro_recall_pct": arg_r_pct,
        "arg_micro_f1_pct": arg_f1_pct,
        "abstention_acc_pct": abstention_acc_pct,
        "exact_call_match_pct": exact_call_match_pct,
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "tokens_per_sec": tokens_per_sec,
        "peak_vram_mb": round(max(0.0, float(peak_vram_mb)), 2),
    }


def _compute_slice_aggregate(
    slice_name: str,
    slice_samples: list[dict[str, Any]],
    model_key: Literal["base_output", "finetuned_output"],
) -> dict[str, Any]:
    """Compute SliceMetricAggregate for a single slice (arg_micro_f1_pct=None on abstention)."""
    n = len(slice_samples)
    if n == 0:
        return {
            "strict_json_valid_pct": 0.0,
            "schema_valid_pct": 0.0,
            "lenient_parse_valid_pct": 0.0,
            "tool_selection_acc_pct": 0.0,
            "arg_micro_f1_pct": None if slice_name == "abstention" else 0.0,
            "exact_call_match_pct": 0.0,
            "latency_p50_ms": 0.0,
        }

    outputs = [s[model_key] for s in slice_samples]
    strict_json_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["strict_json_valid"]) / n, 2
    )
    schema_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["strict_schema_valid"]) / n, 2
    )
    lenient_parse_valid_pct = round(
        100.0 * sum(1 for o in outputs if o["lenient_extracted_calls"] is not None) / n, 2
    )
    tool_selection_acc_pct = round(
        100.0 * sum(1 for o in outputs if o["tool_selection_match"]) / n, 2
    )
    exact_call_match_pct = round(
        100.0 * sum(1 for o in outputs if o["exact_call_match"]) / n, 2
    )
    latency_p50_ms = compute_percentile([float(o["latency_ms"]) for o in outputs], 50.0)

    arg_micro_f1_pct: float | None
    if slice_name == "abstention":
        arg_micro_f1_pct = None
    else:
        _, _, arg_micro_f1_pct = _compute_micro_prf(outputs)

    return {
        "strict_json_valid_pct": strict_json_valid_pct,
        "schema_valid_pct": schema_valid_pct,
        "lenient_parse_valid_pct": lenient_parse_valid_pct,
        "tool_selection_acc_pct": tool_selection_acc_pct,
        "arg_micro_f1_pct": arg_micro_f1_pct,
        "exact_call_match_pct": exact_call_match_pct,
        "latency_p50_ms": latency_p50_ms,
    }


def build_benchmark_report(
    samples_evaluated: list[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    base_peak_vram_mb: float | None = None,
    finetuned_peak_vram_mb: float | None = None,
) -> dict[str, Any]:
    """Assemble a complete Draft 2020-12 compliant BenchmarkReport dictionary."""
    meta_copy = dict(metadata)
    popped_base_vram = meta_copy.pop("base_peak_vram_mb", None)
    popped_ft_vram = meta_copy.pop("finetuned_peak_vram_mb", None)

    resolved_base_vram = (
        float(base_peak_vram_mb)
        if base_peak_vram_mb is not None
        else float(popped_base_vram or 0.0)
    )
    resolved_ft_vram = (
        float(finetuned_peak_vram_mb)
        if finetuned_peak_vram_mb is not None
        else float(popped_ft_vram or 0.0)
    )

    normalized_samples: list[dict[str, Any]] = []
    for sample in samples_evaluated:
        outcome = sample.get("outcome") or classify_outcome(
            sample["base_output"], sample["finetuned_output"]
        )
        normalized_samples.append(
            {
                "id": sample["id"],
                "slice": sample["slice"],
                "user_query": sample["user_query"],
                "tools": sample["tools"],
                "expected_calls": sample["expected_calls"],
                "base_output": sample["base_output"],
                "finetuned_output": sample["finetuned_output"],
                "outcome": outcome,
            }
        )

    base_summary = _compute_summary_aggregate(
        normalized_samples, "base_output", resolved_base_vram
    )
    ft_summary = _compute_summary_aggregate(
        normalized_samples, "finetuned_output", resolved_ft_vram
    )
    summary_deltas = {
        k: round(float(ft_summary[k]) - float(base_summary[k]), 2)
        for k in base_summary
    }
    summary_outcomes = _compute_outcome_counts(normalized_samples)

    by_slice: dict[str, Any] = {}
    for slice_name in SLICE_NAMES:
        slice_subset = [s for s in normalized_samples if s["slice"] == slice_name]
        s_base = _compute_slice_aggregate(slice_name, slice_subset, "base_output")
        s_ft = _compute_slice_aggregate(slice_name, slice_subset, "finetuned_output")
        s_deltas: dict[str, float | None] = {}
        for key in s_base:
            if s_base[key] is None or s_ft[key] is None:
                s_deltas[key] = None
            else:
                s_deltas[key] = round(float(s_ft[key]) - float(s_base[key]), 2)
        by_slice[slice_name] = {
            "sample_count": len(slice_subset),
            "base": s_base,
            "finetuned": s_ft,
            "deltas": s_deltas,
            "outcomes": _compute_outcome_counts(slice_subset),
        }

    return {
        "metadata": meta_copy,
        "summary": {
            "base": base_summary,
            "finetuned": ft_summary,
            "deltas": summary_deltas,
            "outcomes": summary_outcomes,
        },
        "by_slice": by_slice,
        "samples": normalized_samples,
    }


__all__ = [
    "MAX_AST_DEPTH",
    "MAX_RAW_OUTPUT_BYTES",
    "MAX_TOOL_CALLS",
    "CanonicalLeaf",
    "NonStandardJsonConstantError",
    "StrictModeAResult",
    "_reject_nonstandard_constants",
    "align_and_score_calls",
    "build_benchmark_report",
    "check_payload_guards",
    "classify_outcome",
    "compute_percentile",
    "enforce_closed_object_schemas",
    "extract_lenient_calls",
    "flatten_call_leaves",
    "hungarian_max_weight_matching",
    "leaves_match",
    "normalize_leaf_value",
    "score_live_output",
    "score_sample_output",
    "strip_trailing_commas_outside_strings",
    "validate_strict_mode_a",
]
