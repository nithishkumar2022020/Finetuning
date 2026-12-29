"""Tool identifier & Draft 2020-12 JSON Schema canonicalization for ToolForge."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

TOOL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
_META_VALIDATOR = Draft202012Validator(Draft202012Validator.META_SCHEMA)

_VALID_JSON_SCHEMA_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "array", "object", "null"}
)

_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "string": "string",
    "varchar": "string",
    "char": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "short": "integer",
    "int32": "integer",
    "int64": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "decimal": "number",
    "num": "number",
    "float32": "number",
    "float64": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "dict": "object",
    "dictionary": "object",
    "object": "object",
    "map": "object",
    "hashmap": "object",
    "json": "object",
    "null": "null",
    "none": "null",
    "nonetype": "null",
}

_ROOT_SCHEMA_META_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "description",
        "title",
        "$schema",
        "$defs",
        "definitions",
    }
)

_ALLOWED_PROP_SCHEMA_KEYS = frozenset(
    {
        "type",
        "description",
        "title",
        "default",
        "enum",
        "const",
        "format",
        "pattern",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "items",
        "prefixItems",
        "minItems",
        "maxItems",
        "uniqueItems",
        "properties",
        "required",
        "additionalProperties",
        "anyOf",
        "oneOf",
        "allOf",
    }
)

_OPTIONAL_SUFFIX_RE = re.compile(
    r"(?:,\s*optional|\(\s*optional\s*\)|\s+optional)\s*$",
    re.IGNORECASE,
)
_OPTIONAL_WRAPPER_RE = re.compile(r"^optional\[\s*(.+)\s*\]$", re.IGNORECASE)
_ARRAY_WRAPPER_RE = re.compile(r"^(?:list|array|tuple|set)\[\s*(.+)\s*\]$", re.IGNORECASE)
_SECRET_LIKE_TOKEN_RE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}"
    r"|xox[baprs]-[A-Za-z0-9-]{15,}|hf_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{15,})"
)


def redact_secret_like_tokens(text: str) -> str:
    """Redact upstream mock API tokens in public datasets to satisfy GitHub Push Protection."""
    return _SECRET_LIKE_TOKEN_RE.sub("REDACTED_EXAMPLE_TOKEN", text)


def _reject_nonstandard_constants(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {val}")


def canonicalize_tool_name(raw_name: str) -> str:
    """Canonicalize an arbitrary upstream function name to ^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$."""
    text = raw_name.strip() if isinstance(raw_name, str) else str(raw_name).strip()
    replaced = re.sub(r"[\s./:]+", "_", text)
    filtered = re.sub(r"[^a-zA-Z0-9_-]", "", replaced)
    collapsed = re.sub(r"_+", "_", filtered)
    stripped = collapsed.strip("_-")
    if not stripped or not stripped[0].isalpha():
        stripped = f"fn_{stripped}" if stripped else "fn_tool"
    return stripped[:64]


def _unwrap_tool_dict(raw_tool: Any) -> dict[str, Any] | None:
    if not isinstance(raw_tool, dict):
        return None
    inner = raw_tool.get("function")
    if isinstance(inner, dict):
        return inner
    return raw_tool


def build_tool_rename_map(raw_tools: list[dict[str, Any]]) -> dict[str, str] | None:
    """Map orig_name -> canon_name; return None on empty/missing names or canonical collisions."""
    if not isinstance(raw_tools, list) or len(raw_tools) == 0:
        return None

    rename_map: dict[str, str] = {}
    canon_to_orig: dict[str, str] = {}

    for item in raw_tools:
        unwrapped = _unwrap_tool_dict(item)
        if unwrapped is None:
            return None
        orig_name = unwrapped.get("name")
        if not isinstance(orig_name, str) or not orig_name.strip():
            return None
        canon_name = canonicalize_tool_name(orig_name)
        if not TOOL_NAME_RE.match(canon_name):
            return None
        existing_orig = canon_to_orig.get(canon_name)
        if existing_orig is not None and existing_orig != orig_name:
            return None
        canon_to_orig[canon_name] = orig_name
        rename_map[orig_name] = canon_name

    return rename_map


def _is_finite_json_value(val: Any) -> bool:
    if val is None or type(val) is bool or type(val) is int or type(val) is str:
        return True
    if type(val) is float:
        return math.isfinite(val)
    if type(val) is list:
        return all(_is_finite_json_value(x) for x in val)
    if type(val) is dict:
        return all(type(k) is str and _is_finite_json_value(v) for k, v in val.items())
    return False


def _sanitize_json_value(val: Any) -> tuple[bool, Any]:
    """Convert tuples/sets into JSON-compatible values and drop NaN/Inf/unserializable values."""
    if type(val) is str:
        return True, redact_secret_like_tokens(val)
    if val is None or type(val) is bool or type(val) is int:
        return True, val
    if type(val) is float:
        if math.isfinite(val):
            return True, val
        return False, None
    if isinstance(val, (list, tuple)):
        out_list: list[Any] = []
        for item in val:
            ok, clean_item = _sanitize_json_value(item)
            if not ok:
                return False, None
            out_list.append(clean_item)
        return True, out_list
    if isinstance(val, dict):
        out_dict: dict[str, Any] = {}
        for k in sorted(val.keys(), key=lambda x: str(x)):
            if not isinstance(k, str):
                return False, None
            ok, clean_v = _sanitize_json_value(val[k])
            if not ok:
                return False, None
            out_dict[k] = clean_v
        return True, out_dict
    return True, str(val)


def _parse_type_spec(raw_type: Any) -> tuple[str | list[str] | None, bool, dict[str, Any] | None]:
    """Normalize a raw type token into (json_schema_type, marked_optional, inferred_items)."""
    if isinstance(raw_type, str):
        token = raw_type.strip()
        marked_optional = False

        if _OPTIONAL_SUFFIX_RE.search(token):
            marked_optional = True
            token = _OPTIONAL_SUFFIX_RE.sub("", token).strip()

        opt_match = _OPTIONAL_WRAPPER_RE.match(token)
        if opt_match:
            marked_optional = True
            token = opt_match.group(1).strip()

        arr_match = _ARRAY_WRAPPER_RE.match(token)
        if arr_match:
            inner_token = arr_match.group(1).strip()
            inner_type, _, inner_items = _parse_type_spec(inner_token)
            item_schema: dict[str, Any] = {}
            if isinstance(inner_type, str):
                item_schema["type"] = inner_type
            if inner_items is not None:
                item_schema["items"] = inner_items
            return "array", marked_optional, item_schema or None

        lowered = token.lower().strip()
        if "|" in lowered:
            parts = [p.strip() for p in lowered.split("|") if p.strip()]
            mapped_parts: list[str] = []
            for part in parts:
                if part in ("optional", "none", "null"):
                    marked_optional = True
                else:
                    mapped = _TYPE_ALIASES.get(part)
                    if mapped and mapped not in mapped_parts:
                        mapped_parts.append(mapped)
            if len(mapped_parts) == 1:
                return mapped_parts[0], marked_optional, None
            if len(mapped_parts) > 1:
                return mapped_parts, marked_optional, None
            return None, marked_optional, None

        mapped = _TYPE_ALIASES.get(lowered)
        return mapped, marked_optional, None

    if isinstance(raw_type, list):
        marked_optional = False
        mapped_list: list[str] = []
        for elem in raw_type:
            if isinstance(elem, str):
                sub_type, sub_opt, _ = _parse_type_spec(elem)
                if sub_opt:
                    marked_optional = True
                if isinstance(sub_type, str):
                    if sub_type == "null":
                        marked_optional = True
                    if sub_type not in mapped_list:
                        mapped_list.append(sub_type)
        if len(mapped_list) == 1:
            return mapped_list[0], marked_optional, None
        if len(mapped_list) > 1:
            return mapped_list, marked_optional, None
        return None, marked_optional, None

    return None, False, None


def _is_standard_schema_root(params: dict[str, Any]) -> bool:
    """Distinguish a JSON Schema object root from an xLAM/APIGen flat parameter map."""
    raw_type = params.get("type")
    if isinstance(raw_type, str):
        mapped, _, _ = _parse_type_spec(raw_type)
        if mapped == "object":
            return True

    if "type" not in params and isinstance(params.get("properties"), dict):
        props = params["properties"]
        if set(params.keys()).issubset(_ROOT_SCHEMA_META_KEYS):
            if len(props) == 0:
                return True
            if all(isinstance(v, dict) for v in props.values()):
                return True

    return False


def _extract_bool_required_flag(prop_desc: dict[str, Any]) -> bool | None:
    """Pop per-property boolean 'required' flag [D2] while leaving valid object string[] lists."""
    if "required" not in prop_desc:
        return None
    raw_req = prop_desc["required"]
    if isinstance(raw_req, bool):
        prop_desc.pop("required", None)
        return raw_req
    if raw_req is None:
        prop_desc.pop("required", None)
        return None
    if isinstance(raw_req, str):
        lowered = raw_req.strip().lower()
        prop_desc.pop("required", None)
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        return None
    if not isinstance(raw_req, list):
        prop_desc.pop("required", None)
    return None


def _canonicalize_property_schema(raw_desc: Any) -> tuple[dict[str, Any], bool | None, bool, bool]:
    """Canonicalize one property schema node.

    Returns (clean_schema, req_flag, marked_optional, has_non_none_default).
    """
    if isinstance(raw_desc, str):
        prop_desc: dict[str, Any] = {"type": raw_desc}
    elif isinstance(raw_desc, dict):
        prop_desc = copy.deepcopy(raw_desc)
    else:
        return {}, None, False, False

    req_flag = _extract_bool_required_flag(prop_desc)

    raw_type = prop_desc.pop("type", None)
    mapped_type, marked_optional, inferred_items = _parse_type_spec(raw_type)

    has_non_none_default = False
    if "default" in prop_desc:
        raw_default = prop_desc.pop("default")
        if raw_default is not None:
            ok_def, clean_def = _sanitize_json_value(raw_default)
            if ok_def and clean_def is not None:
                prop_desc["default"] = clean_def
                has_non_none_default = True

    clean: dict[str, Any] = {}
    if mapped_type is not None:
        clean["type"] = mapped_type
    elif isinstance(prop_desc.get("properties"), dict):
        clean["type"] = "object"
    elif "items" in prop_desc:
        clean["type"] = "array"

    if isinstance(prop_desc.get("description"), str) and prop_desc["description"].strip():
        clean["description"] = redact_secret_like_tokens(prop_desc["description"].strip())
    if isinstance(prop_desc.get("title"), str) and prop_desc["title"].strip():
        clean["title"] = redact_secret_like_tokens(prop_desc["title"].strip())

    if "default" in prop_desc:
        clean["default"] = prop_desc["default"]

    if "enum" in prop_desc:
        raw_enum = prop_desc["enum"]
        if isinstance(raw_enum, list) and len(raw_enum) > 0:
            clean_enum: list[Any] = []
            for item in raw_enum:
                ok_e, val_e = _sanitize_json_value(item)
                if ok_e and val_e not in clean_enum:
                    clean_enum.append(val_e)
            if clean_enum:
                clean["enum"] = clean_enum

    if "const" in prop_desc:
        ok_c, val_c = _sanitize_json_value(prop_desc["const"])
        if ok_c:
            clean["const"] = val_c

    for str_kw in ("format", "pattern"):
        val_kw = prop_desc.get(str_kw)
        if isinstance(val_kw, str) and val_kw:
            if str_kw == "pattern":
                try:
                    re.compile(val_kw)
                except re.error:
                    continue
            clean[str_kw] = val_kw

    for int_kw in ("minLength", "maxLength", "minItems", "maxItems"):
        val_int = prop_desc.get(int_kw)
        if type(val_int) is int and val_int >= 0:
            clean[int_kw] = val_int

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        val_num = prop_desc.get(num_kw)
        if (
            isinstance(val_num, (int, float))
            and not isinstance(val_num, bool)
            and math.isfinite(val_num)
        ):
            if num_kw == "multipleOf" and val_num <= 0:
                continue
            clean[num_kw] = val_num

    if isinstance(prop_desc.get("uniqueItems"), bool):
        clean["uniqueItems"] = prop_desc["uniqueItems"]

    effective_type = clean.get("type")
    is_array = effective_type == "array" or (
        isinstance(effective_type, list) and "array" in effective_type
    )
    is_object = effective_type == "object" or (
        isinstance(effective_type, list) and "object" in effective_type
    )

    if "items" in prop_desc:
        raw_items = prop_desc["items"]
        if isinstance(raw_items, bool):
            clean["items"] = raw_items
        elif isinstance(raw_items, (dict, str)):
            item_clean, _, _, _ = _canonicalize_property_schema(raw_items)
            clean["items"] = item_clean
        elif isinstance(raw_items, list):
            canon_list_items = [
                _canonicalize_property_schema(elem)[0]
                for elem in raw_items
                if isinstance(elem, (dict, str))
            ]
            if len(canon_list_items) == 1:
                clean["items"] = canon_list_items[0]
            elif len(canon_list_items) > 1:
                clean["items"] = {"anyOf": canon_list_items}
            else:
                clean["items"] = {}
    elif is_array and inferred_items is not None:
        clean["items"] = inferred_items

    if isinstance(prop_desc.get("prefixItems"), list):
        prefix_clean = [
            _canonicalize_property_schema(elem)[0]
            for elem in prop_desc["prefixItems"]
            if isinstance(elem, (dict, str))
        ]
        if prefix_clean:
            clean["prefixItems"] = prefix_clean

    for comb_kw in ("anyOf", "oneOf", "allOf"):
        raw_comb = prop_desc.get(comb_kw)
        if isinstance(raw_comb, list) and len(raw_comb) > 0:
            comb_items = [
                _canonicalize_property_schema(sub)[0]
                for sub in raw_comb
                if isinstance(sub, (dict, str))
            ]
            if comb_items:
                clean[comb_kw] = comb_items

    if is_object or isinstance(prop_desc.get("properties"), dict):
        clean["type"] = "object" if effective_type is None else clean["type"]
        raw_sub_props = prop_desc.get("properties")
        sub_props: dict[str, Any] = {}
        parent_req_set: set[str] = set()
        if isinstance(prop_desc.get("required"), list):
            for r_item in prop_desc["required"]:
                if isinstance(r_item, str) and r_item.strip():
                    parent_req_set.add(r_item)

        if isinstance(raw_sub_props, dict):
            for sub_name in sorted(raw_sub_props.keys(), key=lambda x: str(x)):
                if not isinstance(sub_name, str) or not sub_name:
                    continue
                sub_schema, sub_req_flag, sub_opt, _ = _canonicalize_property_schema(
                    raw_sub_props[sub_name]
                )
                sub_props[sub_name] = sub_schema
                if sub_req_flag is True:
                    parent_req_set.add(sub_name)
                elif sub_req_flag is False or sub_opt:
                    parent_req_set.discard(sub_name)

        clean["properties"] = sub_props
        addl = prop_desc.get("additionalProperties")
        clean_addl = True if addl is True else False
        clean["additionalProperties"] = clean_addl
        if not clean_addl:
            valid_req = sorted(k for k in parent_req_set if k in sub_props)
        else:
            valid_req = sorted(parent_req_set)
        clean["required"] = valid_req
    else:
        # Ensure non-object schemas never retain stray 'required' keys
        clean.pop("required", None)

    return clean, req_flag, marked_optional, has_non_none_default


def canonicalize_parameters(raw_params: Any) -> dict[str, Any]:
    """Canonicalize upstream tool parameters into strict Draft 2020-12 object schema."""
    params = copy.deepcopy(raw_params)
    if isinstance(params, str):
        stripped = params.strip()
        if not stripped:
            params = {}
        else:
            try:
                params = json.loads(stripped, parse_constant=_reject_nonstandard_constants)
            except (ValueError, TypeError):
                params = {}

    if not isinstance(params, dict) or len(params) == 0:
        return {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    if _is_standard_schema_root(params):
        raw_props = params.get("properties")
        props_dict = raw_props if isinstance(raw_props, dict) else {}
        explicit_addl = params.get("additionalProperties") is True

        req_names: set[str] = set()
        raw_req_list = params.get("required")
        if isinstance(raw_req_list, list):
            for r_item in raw_req_list:
                if isinstance(r_item, str) and r_item.strip():
                    req_names.add(r_item)

        canon_props: dict[str, dict[str, Any]] = {}
        for prop_name in sorted(props_dict.keys(), key=lambda x: str(x)):
            if not isinstance(prop_name, str) or not prop_name:
                continue
            prop_schema, req_flag, marked_opt, _ = _canonicalize_property_schema(
                props_dict[prop_name]
            )
            canon_props[prop_name] = prop_schema
            if req_flag is True:
                req_names.add(prop_name)
            elif req_flag is False or marked_opt:
                req_names.discard(prop_name)

        if not explicit_addl:
            sorted_req = sorted(k for k in req_names if k in canon_props)
        else:
            sorted_req = sorted(req_names)

        result: dict[str, Any] = {
            "type": "object",
            "properties": canon_props,
            "required": sorted_req,
            "additionalProperties": explicit_addl,
        }
        return result

    # xLAM / APIGen flat parameter dictionary upgrade
    canon_flat_props: dict[str, dict[str, Any]] = {}
    flat_required: set[str] = set()
    for param_name in sorted(params.keys(), key=lambda x: str(x)):
        if not isinstance(param_name, str) or not param_name:
            continue
        raw_entry = params[param_name]
        if not isinstance(raw_entry, (dict, str)):
            continue
        prop_schema, req_flag, marked_opt, has_default = _canonicalize_property_schema(raw_entry)
        canon_flat_props[param_name] = prop_schema
        is_req = req_flag is True or (
            req_flag is None and not marked_opt and not has_default
        )
        if is_req:
            flat_required.add(param_name)

    return {
        "type": "object",
        "properties": canon_flat_props,
        "required": sorted(flat_required),
        "additionalProperties": False,
    }


def canonicalize_tool_definition(
    raw_tool: dict[str, Any],
    canon_name: str | None = None,
) -> dict[str, Any] | None:
    """Build a Draft 2020-12 validated ToolDefinition dict or return None on SchemaError."""
    unwrapped = _unwrap_tool_dict(raw_tool)
    if unwrapped is None:
        return None

    if canon_name is None:
        orig_name = unwrapped.get("name")
        if not isinstance(orig_name, str) or not orig_name.strip():
            return None
        resolved_name = canonicalize_tool_name(orig_name)
    else:
        resolved_name = canon_name

    if not TOOL_NAME_RE.match(resolved_name):
        return None

    raw_desc = unwrapped.get("description")
    if isinstance(raw_desc, str) and raw_desc.strip():
        description = redact_secret_like_tokens(raw_desc.strip())[:2048]
    else:
        description = f"Invoke tool {resolved_name}."

    raw_params = (
        unwrapped["parameters"]
        if "parameters" in unwrapped
        else unwrapped.get("arguments", {})
    )
    canon_params = canonicalize_parameters(raw_params)

    try:
        for _err in _META_VALIDATOR.iter_errors(canon_params):
            return None
    except (SchemaError, Exception):
        return None

    return {
        "name": resolved_name,
        "description": description,
        "parameters": canon_params,
    }


def enforce_closed_object_schemas(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively copy a JSON Schema and set additionalProperties: False unless explicitly True."""
    cloned = copy.deepcopy(schema)

    def _walk(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        node_type = node.get("type")
        is_obj = (
            node_type == "object"
            or (isinstance(node_type, list) and "object" in node_type)
            or ("properties" in node and node_type is None)
        )
        if is_obj and node.get("additionalProperties") is not True:
            node["additionalProperties"] = False

        props = node.get("properties")
        if isinstance(props, dict):
            for k, v in props.items():
                props[k] = _walk(v)

        items = node.get("items")
        if isinstance(items, dict):
            node["items"] = _walk(items)

        prefix_items = node.get("prefixItems")
        if isinstance(prefix_items, list):
            node["prefixItems"] = [_walk(x) for x in prefix_items]

        for comb_kw in ("anyOf", "oneOf", "allOf"):
            comb = node.get(comb_kw)
            if isinstance(comb, list):
                node[comb_kw] = [_walk(x) for x in comb]

        return node

    return _walk(cloned)


def validate_calls_against_tools(
    calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Validate tool calls strictly against Draft 2020-12 closed-object ToolDefinitions."""
    errors: list[str] = []
    if not isinstance(calls, list) or len(calls) > 16:
        return False, ["Calls must be a list of at most 16 items."]
    if not isinstance(tools, list) or len(tools) == 0:
        return False, ["Candidate tools list must be non-empty."]

    validators_by_name: dict[str, Draft202012Validator] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            return False, ["Invalid tool definition object."]
        t_name = tool.get("name")
        t_params = tool.get("parameters")
        if not isinstance(t_name, str) or not TOOL_NAME_RE.match(t_name):
            return False, [f"Invalid tool name: {t_name!r}"]
        if not isinstance(t_params, dict):
            return False, [f"Invalid parameters schema for tool {t_name}"]
        closed_schema = enforce_closed_object_schemas(t_params)
        try:
            if any(True for _ in _META_VALIDATOR.iter_errors(closed_schema)):
                return False, [f"SchemaError on tool {t_name}: invalid Draft 2020-12 schema"]
            validators_by_name[t_name] = Draft202012Validator(closed_schema)
        except (SchemaError, Exception) as exc:
            return False, [f"SchemaError on tool {t_name}: {exc}"]

    for idx, call in enumerate(calls):
        if not isinstance(call, dict) or set(call.keys()) != {"name", "arguments"}:
            errors.append(f"Call[{idx}]: Expected exact keys 'name' and 'arguments'.")
            continue
        c_name = call.get("name")
        c_args = call.get("arguments")
        if not isinstance(c_name, str) or not c_name:
            errors.append(f"Call[{idx}]: Non-empty string 'name' required.")
            continue
        if not isinstance(c_args, dict):
            errors.append(f"Call[{idx}]: 'arguments' must be a JSON object.")
            continue
        if not _is_finite_json_value(c_args):
            errors.append(f"Call[{idx}]: 'arguments' contains non-finite or non-JSON values.")
            continue
        validator = validators_by_name.get(c_name)
        if validator is None:
            errors.append(f"Call[{idx}]: Hallucinated tool: {c_name}")
            continue
        val_errors = sorted(
            validator.iter_errors(c_args),
            key=lambda e: ([str(p) for p in e.absolute_path], e.message),
        )
        for v_err in val_errors:
            loc = ".".join(str(p) for p in v_err.absolute_path) or "$"
            errors.append(f"Call[{idx}] ({c_name}) at {loc}: {v_err.message}")

    return len(errors) == 0, errors


def _sort_json_keys(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _sort_json_keys(val[k]) for k in sorted(val.keys())}
    if isinstance(val, list):
        return [_sort_json_keys(x) for x in val]
    return val


def canonicalize_sample_tools_and_calls(
    raw_tools: list[dict[str, Any]],
    raw_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Canonicalize sample tools & ground-truth calls and enforce two-way schema validation."""
    if not isinstance(raw_tools, list) or not (1 <= len(raw_tools) <= 16):
        return None
    if not isinstance(raw_calls, list) or len(raw_calls) > 16:
        return None

    rename_map = build_tool_rename_map(raw_tools)
    if rename_map is None:
        return None

    canon_tools: list[dict[str, Any]] = []
    seen_canon_tools: dict[str, dict[str, Any]] = {}
    for rt in raw_tools:
        unwrapped = _unwrap_tool_dict(rt)
        if unwrapped is None:
            return None
        orig_name = unwrapped["name"]
        c_name = rename_map[orig_name]
        canon_td = canonicalize_tool_definition(rt, canon_name=c_name)
        if canon_td is None:
            return None
        if c_name in seen_canon_tools:
            if seen_canon_tools[c_name] != canon_td:
                return None
            continue
        seen_canon_tools[c_name] = canon_td
        canon_tools.append(canon_td)

    if not (1 <= len(canon_tools) <= 16):
        return None

    canon_calls: list[dict[str, Any]] = []
    for rc in raw_calls:
        if not isinstance(rc, dict):
            return None
        raw_c_name = rc.get("name")
        raw_c_args = rc.get("arguments")
        if not isinstance(raw_c_name, str) or not raw_c_name.strip():
            return None
        if not isinstance(raw_c_args, dict):
            return None
        if not _is_finite_json_value(raw_c_args):
            return None
        mapped_name = rename_map.get(raw_c_name, raw_c_name)
        canon_calls.append(
            {
                "name": mapped_name,
                "arguments": _sort_json_keys(copy.deepcopy(raw_c_args)),
            }
        )

    valid, _ = validate_calls_against_tools(canon_calls, canon_tools)
    if not valid:
        return None

    return canon_tools, canon_calls


__all__ = [
    "TOOL_NAME_RE",
    "build_tool_rename_map",
    "canonicalize_parameters",
    "canonicalize_sample_tools_and_calls",
    "canonicalize_tool_definition",
    "canonicalize_tool_name",
    "enforce_closed_object_schemas",
    "validate_calls_against_tools",
]
