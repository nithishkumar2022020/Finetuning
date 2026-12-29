"""Validate ToolForge telemetry artifacts against Draft 2020-12 schemas and sync to dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
DEFAULT_PUBLIC_DATA_DIR: Path = REPO_ROOT / "dashboard" / "public" / "data"
DEFAULT_SCHEMAS_PATH: Path = REPO_ROOT / "schemas" / "schemas.json"
DEFAULT_TEST_JSONL_PATH: Path = REPO_ROOT / "data" / "processed" / "test_50.jsonl"


class ArtifactSchemaValidationError(ValidationError, ValueError):
    """Schema contract violation subclassing both jsonschema.ValidationError and ValueError."""


def _reject_nonstandard_constants(token: str) -> NoReturn:
    """Reject NaN, Infinity, and -Infinity to enforce strict RFC 8259 JSON compliance."""
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden by RFC 8259.")


def load_strict_json(path: Path | str) -> Any:
    """Load and parse a UTF-8 JSON file while strictly rejecting NaN and Infinity constants."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Required JSON file does not exist: {file_path}")
    raw_text = file_path.read_text(encoding="utf-8")
    try:
        return json.loads(raw_text, parse_constant=_reject_nonstandard_constants)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {file_path}: {exc}") from exc


def build_schema_registry(schemas: dict[str, Any]) -> Registry:
    """Meta-validate the Draft 2020-12 schema bundle and register its canonical $id resource."""
    if not isinstance(schemas, dict):
        raise ValueError("Root schema registry payload must be a JSON object.")
    Draft202012Validator.check_schema(schemas)
    schema_id = schemas.get("$id")
    if not isinstance(schema_id, str) or not schema_id:
        raise ValueError("Schema registry is missing a non-empty string '$id'.")
    resource = Resource.from_contents(schemas, default_specification=DRAFT202012)
    return Registry().with_resource(schema_id, resource)


def validate_against_def(
    instance: Any,
    schemas: dict[str, Any],
    def_name: str,
    registry: Registry | None = None,
) -> None:
    """Validate an instance against `#/$defs/<def_name>` in the canonical schema registry."""
    defs = schemas.get("$defs")
    if not isinstance(defs, dict) or def_name not in defs:
        raise ValueError(f"Definition {def_name!r} not found in schemas['$defs'].")
    active_registry = registry if registry is not None else build_schema_registry(schemas)
    ref_schema: dict[str, Any] = {
        "$schema": schemas.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$ref": f"{schemas['$id']}#/$defs/{def_name}",
    }
    validator = Draft202012Validator(
        ref_schema,
        registry=active_registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    try:
        validator.validate(instance)
    except ValidationError as exc:
        raise ArtifactSchemaValidationError(
            f"{def_name} validation failed at {exc.json_path}: {exc.message}"
        ) from exc


def sync_dashboard_data(
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    public_data_dir: Path | str = DEFAULT_PUBLIC_DATA_DIR,
    schemas_path: Path | str = DEFAULT_SCHEMAS_PATH,
    test_jsonl: Path | str | None = DEFAULT_TEST_JSONL_PATH,
) -> dict[str, Any]:
    """Validate benchmark & training artifacts and write copies to dashboard/public/data."""
    artifacts_root = Path(artifacts_dir)
    dest_dir = Path(public_data_dir)
    schema_file = Path(schemas_path)
    test_jsonl_file = Path(test_jsonl) if test_jsonl is not None else None

    schemas = load_strict_json(schema_file)
    registry = build_schema_registry(schemas)

    benchmark_src = artifacts_root / "benchmark_report.json"
    metrics_src = artifacts_root / "training_metrics.json"

    benchmark_report = load_strict_json(benchmark_src)
    validate_against_def(benchmark_report, schemas, "BenchmarkReport", registry=registry)

    training_metrics = load_strict_json(metrics_src)
    validate_against_def(training_metrics, schemas, "TrainingMetrics", registry=registry)

    if test_jsonl_file is not None and test_jsonl_file.exists():
        actual_test_sha256 = hashlib.sha256(test_jsonl_file.read_bytes()).hexdigest()
        reported_sha256 = benchmark_report["metadata"]["test_set_sha256"]
        if reported_sha256 != actual_test_sha256:
            raise ValueError(
                "BenchmarkReport metadata.test_set_sha256 mismatch against test_50.jsonl: "
                f"expected {actual_test_sha256}, got {reported_sha256}."
            )

    dest_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dest = dest_dir / "benchmark_report.json"
    metrics_dest = dest_dir / "training_metrics.json"

    benchmark_payload = (
        json.dumps(benchmark_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    metrics_payload = (
        json.dumps(training_metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )

    benchmark_dest.write_text(benchmark_payload, encoding="utf-8")
    metrics_dest.write_text(metrics_payload, encoding="utf-8")

    return {
        "benchmark_report_dest": str(benchmark_dest),
        "training_metrics_dest": str(metrics_dest),
        "sample_count": int(benchmark_report["metadata"]["sample_count"]),
        "is_placeholder": bool(
            benchmark_report["metadata"]["is_placeholder"] or training_metrics["is_placeholder"]
        ),
        "test_set_sha256": str(benchmark_report["metadata"]["test_set_sha256"]),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for dashboard artifact synchronization."""
    parser = argparse.ArgumentParser(
        description="Validate ToolForge artifacts and sync JSON telemetry to dashboard/public/data."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory containing benchmark_report.json and training_metrics.json.",
    )
    parser.add_argument(
        "--public-data-dir",
        type=Path,
        default=DEFAULT_PUBLIC_DATA_DIR,
        help="Destination directory for static frontend JSON data.",
    )
    parser.add_argument(
        "--schemas-path",
        type=Path,
        default=DEFAULT_SCHEMAS_PATH,
        help="Path to canonical Draft 2020-12 schemas.json.",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=DEFAULT_TEST_JSONL_PATH,
        help="Optional path to held-out test_50.jsonl for SHA-256 lock verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on validation or I/O failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = sync_dashboard_data(
            artifacts_dir=args.artifacts_dir,
            public_data_dir=args.public_data_dir,
            schemas_path=args.schemas_path,
            test_jsonl=args.test_jsonl,
        )
    except (FileNotFoundError, ValueError, ValidationError, SchemaError, OSError) as exc:
        print(f"[sync_dashboard_data] ERROR: {exc}", file=sys.stderr)
        return 1

    mode_label = "placeholder" if result["is_placeholder"] else "verified-gpu"
    print(
        f"[sync_dashboard_data] Synced {result['sample_count']} samples ({mode_label}) -> "
        f"{result['benchmark_report_dest']} & {result['training_metrics_dest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
