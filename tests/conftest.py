"""Shared pytest fixtures, Draft 2020-12 schema validators, and script import helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SCHEMAS_PATH: Path = REPO_ROOT / "schemas" / "schemas.json"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
PROCESSED_DATA_DIR: Path = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
NOTEBOOK_PATH: Path = REPO_ROOT / "notebooks" / "qwen25_3b_qlora_toolforge.ipynb"


def load_script_module(script_stem: str) -> ModuleType:
    """Import a standalone script from `/tmp/Finetuning/scripts/<script_stem>.py` cleanly."""
    module_name = f"_toolforge_script_{script_stem}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    script_path = SCRIPTS_DIR / f"{script_stem}.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Expected script file not found: {script_path}")

    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to create module spec for {script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_schemas_bundle(schemas_path: Path = SCHEMAS_PATH) -> dict[str, Any]:
    """Load and meta-validate canonical Draft 2020-12 `schemas/schemas.json`."""
    raw = json.loads(schemas_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(raw)
    return dict(raw)


def make_schema_def_validator(
    schemas: dict[str, Any],
    def_name: str,
) -> Draft202012Validator:
    """Create a Draft 2020-12 validator anchored at `#/$defs/<def_name>`."""
    schema_id = str(schemas["$id"])
    resource = Resource.from_contents(schemas, default_specification=DRAFT202012)
    registry: Registry[Any] = Registry().with_resource(schema_id, resource)
    return Draft202012Validator(
        {
            "$schema": schemas["$schema"],
            "$ref": f"{schema_id}#/$defs/{def_name}",
        },
        registry=registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )


@pytest.fixture(scope="session")
def schemas_path() -> Path:
    """Session-scoped path to `schemas/schemas.json`."""
    return SCHEMAS_PATH


@pytest.fixture(scope="session")
def processed_data_dir() -> Path:
    """Session-scoped path to `data/processed`."""
    return PROCESSED_DATA_DIR


@pytest.fixture(scope="session")
def notebook_path() -> Path:
    """Session-scoped path to `notebooks/qwen25_3b_qlora_toolforge.ipynb`."""
    return NOTEBOOK_PATH


@pytest.fixture(scope="session")
def schemas_bundle() -> dict[str, Any]:
    """Session-scoped canonical `schemas/schemas.json` dictionary."""
    return load_schemas_bundle(SCHEMAS_PATH)


@pytest.fixture(scope="session")
def schema_validator_factory(schemas_bundle: dict[str, Any]) -> Any:
    """Factory returning a Draft 2020-12 validator for `#/$defs/<def_name>`."""

    def _factory(def_name: str) -> Draft202012Validator:
        return make_schema_def_validator(schemas_bundle, def_name)

    return _factory


@pytest.fixture(scope="session")
def sync_dashboard_mod() -> ModuleType:
    """Session-scoped imported `scripts/sync_dashboard_data.py` module."""
    return load_script_module("sync_dashboard_data")


@pytest.fixture(scope="session")
def verify_artifacts_mod() -> ModuleType:
    """Session-scoped imported `scripts/verify_artifacts.py` module."""
    return load_script_module("verify_artifacts")


@pytest.fixture()
def weather_tool() -> dict[str, Any]:
    """Canonical `get_weather` ToolDefinition fixture."""
    return {
        "name": "get_weather",
        "description": "Retrieve current weather conditions for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name."},
                "unit": {"type": "string", "enum": ["C", "F"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    }


@pytest.fixture()
def finance_tools() -> list[dict[str, Any]]:
    """Six canonical finance ToolDefinitions for multi-tool selection and abstention tests."""
    return [
        {
            "name": "get_stock",
            "description": "Fetch financial metrics for an equity ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "period": {"type": "string", "enum": ["annual", "quarterly"]},
                },
                "required": ["ticker", "period"],
                "additionalProperties": False,
            },
        },
        {
            "name": "get_fx_rate",
            "description": "Retrieve spot FX rate between two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["base", "quote"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_bond_yields",
            "description": "Fetch sovereign bond yields for a country.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "tenor_years": {"type": "integer"},
                },
                "required": ["country", "tenor_years"],
                "additionalProperties": False,
            },
        },
        {
            "name": "calculate_sharpe",
            "description": "Compute annualized Sharpe ratio for a portfolio.",
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio_id": {"type": "string"},
                    "risk_free_rate": {"type": "number"},
                },
                "required": ["portfolio_id", "risk_free_rate"],
                "additionalProperties": False,
            },
        },
        {
            "name": "get_option_chain",
            "description": "Fetch listed options chain for an equity symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "expiry": {"type": "string"},
                },
                "required": ["symbol", "expiry"],
                "additionalProperties": False,
            },
        },
        {
            "name": "get_dividend_history",
            "description": "Retrieve historical cash dividends for a ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "years": {"type": "integer"},
                },
                "required": ["ticker"],
                "additionalProperties": False,
            },
        },
    ]
