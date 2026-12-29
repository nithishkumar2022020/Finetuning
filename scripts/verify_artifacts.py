"""CI & release integrity gate for ToolForge datasets, SHA-256 locks, and GPU artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NoReturn

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
DEFAULT_SCHEMAS_PATH: Path = REPO_ROOT / "schemas" / "schemas.json"
DEFAULT_TEST_JSONL_PATH: Path = REPO_ROOT / "data" / "processed" / "test_50.jsonl"
DEFAULT_MANIFEST_PATH: Path = REPO_ROOT / "data" / "processed" / "manifest.json"

EXPECTED_TEST_SAMPLE_COUNT: int = 50
EXPECTED_TEST_SLICE_COUNTS: dict[str, int] = {
    "single_tool": 12,
    "multi_tool_selection": 14,
    "parallel_calls": 12,
    "abstention": 12,
}
MIN_REAL_GPU_SCHEMA_VALID_PCT: float = 92.0


class ArtifactVerificationError(ValidationError, ValueError):
    """Schema verification failure subclassing both jsonschema.ValidationError and ValueError."""


def _reject_nonstandard_constants(token: str) -> NoReturn:
    """Reject NaN, Infinity, and -Infinity to enforce strict RFC 8259 JSON compliance."""
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden by RFC 8259.")


def _load_strict_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file while rejecting non-standard float constants."""
    if not path.exists():
        raise FileNotFoundError(f"Required JSON artifact is missing: {path}")
    raw_text = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw_text, parse_constant=_reject_nonstandard_constants)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {path}: {exc}") from exc


def _build_registry(schemas: dict[str, Any]) -> Registry:
    """Meta-validate schemas.json and return a Draft 2020-12 referencing Registry."""
    if not isinstance(schemas, dict):
        raise ValueError("Root schemas.json payload must be a JSON object.")
    Draft202012Validator.check_schema(schemas)
    schema_id = schemas.get("$id")
    if not isinstance(schema_id, str) or not schema_id:
        raise ValueError("schemas.json is missing a valid string '$id'.")
    resource = Resource.from_contents(schemas, default_specification=DRAFT202012)
    return Registry().with_resource(schema_id, resource)


def _make_def_validator(
    schemas: dict[str, Any],
    registry: Registry,
    def_name: str,
) -> Draft202012Validator:
    """Construct a Draft 2020-12 validator targeting `#/$defs/<def_name>`."""
    defs = schemas.get("$defs")
    if not isinstance(defs, dict) or def_name not in defs:
        raise ValueError(f"Definition {def_name!r} not found in schemas['$defs'].")
    ref_schema: dict[str, Any] = {
        "$schema": schemas.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$ref": f"{schemas['$id']}#/$defs/{def_name}",
    }
    return Draft202012Validator(
        ref_schema,
        registry=registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )


def _validate_or_raise(validator: Draft202012Validator, instance: Any, label: str) -> None:
    """Validate an instance and wrap any ValidationError as ArtifactVerificationError."""
    try:
        validator.validate(instance)
    except ValidationError as exc:
        raise ArtifactVerificationError(
            f"{label} failed schema validation at {exc.json_path}: {exc.message}"
        ) from exc


def verify_artifacts(
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    schemas_path: Path | str = DEFAULT_SCHEMAS_PATH,
    test_jsonl: Path | str = DEFAULT_TEST_JSONL_PATH,
    manifest_path: Path | str | None = DEFAULT_MANIFEST_PATH,
    *,
    require_real_gpu: bool = False,
    allow_placeholder: bool | None = None,
) -> dict[str, Any]:
    """Verify Draft 2020-12 contracts, test_50 stratification, SHA-256 locks, and GPU gates."""
    if allow_placeholder is not None:
        if require_real_gpu and allow_placeholder:
            raise ValueError("require_real_gpu and allow_placeholder cannot both be True.")
        if not allow_placeholder:
            require_real_gpu = True

    artifacts_root = Path(artifacts_dir)
    schema_file = Path(schemas_path)
    test_file = Path(test_jsonl)
    manifest_file = Path(manifest_path) if manifest_path is not None else None

    # 1. Meta-validate schemas/schemas.json
    schemas = _load_strict_json(schema_file)
    registry = _build_registry(schemas)

    sample_validator = _make_def_validator(schemas, registry, "DatasetSample")
    report_validator = _make_def_validator(schemas, registry, "BenchmarkReport")
    metrics_validator = _make_def_validator(schemas, registry, "TrainingMetrics")

    # 2. Parse and validate data/processed/test_50.jsonl
    if not test_file.exists():
        raise FileNotFoundError(f"Held-out test split does not exist: {test_file}")
    test_raw_bytes = test_file.read_bytes()
    raw_lines = test_raw_bytes.decode("utf-8").splitlines()
    if any(not line.strip() for line in raw_lines):
        raise ValueError(f"Blank line detected in {test_file}; expected 50 strict JSONL lines.")
    if len(raw_lines) != EXPECTED_TEST_SAMPLE_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_TEST_SAMPLE_COUNT} lines in {test_file}, "
            f"found {len(raw_lines)}."
        )

    test_samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_sample_shas: set[str] = set()
    slice_counts: Counter[str] = Counter()

    for line_idx, raw_line in enumerate(raw_lines, start=1):
        try:
            sample = json.loads(raw_line, parse_constant=_reject_nonstandard_constants)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {test_file}:{line_idx}: {exc}") from exc
        _validate_or_raise(sample_validator, sample, f"DatasetSample[{line_idx}]")
        sample_id = str(sample["id"])
        sample_sha = str(sample["sha256"])
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample id {sample_id!r} in {test_file}.")
        if sample_sha in seen_sample_shas:
            raise ValueError(f"Duplicate sample sha256 {sample_sha!r} in {test_file}.")
        seen_ids.add(sample_id)
        seen_sample_shas.add(sample_sha)
        slice_counts[str(sample["slice"])] += 1
        test_samples.append(sample)

    actual_slice_dict = {k: slice_counts.get(k, 0) for k in EXPECTED_TEST_SLICE_COUNTS}
    if dict(slice_counts) != EXPECTED_TEST_SLICE_COUNTS:
        raise ValueError(
            f"Invalid slice distribution in {test_file}: expected {EXPECTED_TEST_SLICE_COUNTS}, "
            f"got {dict(slice_counts)} (normalized: {actual_slice_dict})."
        )

    # 3. Compute test_50.jsonl SHA-256 and cross-check manifest.json if present
    test_sha256 = hashlib.sha256(test_raw_bytes).hexdigest()
    if manifest_file is not None and manifest_file.exists():
        manifest = _load_strict_json(manifest_file)
        if not isinstance(manifest, dict):
            raise ValueError(f"Manifest at {manifest_file} must be a JSON object.")
        manifest_test_sha = manifest.get("test_set_sha256")
        if manifest_test_sha != test_sha256:
            raise ValueError(
                f"Manifest test_set_sha256 mismatch: manifest has {manifest_test_sha!r}, "
                f"test_50.jsonl computed {test_sha256!r}."
            )

    # 4. Parse and validate benchmark_report.json and training_metrics.json
    report_path = artifacts_root / "benchmark_report.json"
    metrics_path = artifacts_root / "training_metrics.json"

    report = _load_strict_json(report_path)
    _validate_or_raise(report_validator, report, "BenchmarkReport")

    metrics = _load_strict_json(metrics_path)
    _validate_or_raise(metrics_validator, metrics, "TrainingMetrics")

    if report["metadata"]["sample_count"] != EXPECTED_TEST_SAMPLE_COUNT:
        raise ValueError(
            f"BenchmarkReport metadata.sample_count must be {EXPECTED_TEST_SAMPLE_COUNT}, "
            f"got {report['metadata']['sample_count']}."
        )
    if len(report["samples"]) != EXPECTED_TEST_SAMPLE_COUNT:
        raise ValueError(
            f"BenchmarkReport samples length must be {EXPECTED_TEST_SAMPLE_COUNT}, "
            f"got {len(report['samples'])}."
        )
    if report["metadata"]["test_set_sha256"] != test_sha256:
        raise ValueError(
            "BenchmarkReport metadata.test_set_sha256 does not match test_50.jsonl: "
            f"report has {report['metadata']['test_set_sha256']!r}, expected {test_sha256!r}."
        )

    report_ids = [str(s["id"]) for s in report["samples"]]
    expected_ids = [str(s["id"]) for s in test_samples]
    if report_ids != expected_ids:
        raise ValueError(
            "BenchmarkReport sample ID sequence does not match test_50.jsonl ID sequence."
        )

    # 5. Placeholder vs Real-GPU Gate
    report_is_placeholder = report["metadata"]["is_placeholder"]
    metrics_is_placeholder = metrics["is_placeholder"]
    quantization = str(report["metadata"]["quantization"])
    ft_schema_valid_pct = float(report["summary"]["finetuned"]["schema_valid_pct"])

    if require_real_gpu:
        if report_is_placeholder is not False:
            raise ValueError(
                "Real-GPU gate failed: benchmark_report.json metadata.is_placeholder is True."
            )
        if metrics_is_placeholder is not False:
            raise ValueError(
                "Real-GPU gate failed: training_metrics.json is_placeholder is True."
            )
        if quantization == "mock-cpu":
            raise ValueError(
                "Real-GPU gate failed: benchmark_report.json metadata.quantization is 'mock-cpu'."
            )
        if ft_schema_valid_pct < MIN_REAL_GPU_SCHEMA_VALID_PCT:
            raise ValueError(
                f"Real-GPU quality gate failed: finetuned schema_valid_pct={ft_schema_valid_pct}% "
                f"is below required {MIN_REAL_GPU_SCHEMA_VALID_PCT}%."
            )
    elif report_is_placeholder is False and ft_schema_valid_pct < MIN_REAL_GPU_SCHEMA_VALID_PCT:
        raise ValueError(
            f"Non-placeholder BenchmarkReport failed quality gate: "
            f"finetuned schema_valid_pct={ft_schema_valid_pct}% < {MIN_REAL_GPU_SCHEMA_VALID_PCT}%."
        )

    return {
        "ok": True,
        "mode": "require_real_gpu" if require_real_gpu else "allow_placeholder",
        "is_placeholder": bool(report_is_placeholder or metrics_is_placeholder),
        "sample_count": len(report["samples"]),
        "test_set_sha256": test_sha256,
        "quantization": quantization,
        "finetuned_schema_valid_pct": ft_schema_valid_pct,
        "finetuned_exact_call_match_pct": float(
            report["summary"]["finetuned"]["exact_call_match_pct"]
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ToolForge artifact integrity verification."""
    parser = argparse.ArgumentParser(
        description="Verify ToolForge schemas, frozen test_50 SHA-256 lock, and GPU gates."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--allow-placeholder",
        action="store_true",
        help="Allow pre-GPU staging telemetry with is_placeholder=true (default).",
    )
    mode_group.add_argument(
        "--require-real-gpu",
        action="store_true",
        help="Require real GPU telemetry (is_placeholder=false, quantization!='mock-cpu', >=92%%).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory containing benchmark_report.json and training_metrics.json.",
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
        help="Path to held-out test_50.jsonl.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to data/processed/manifest.json (verified if present).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 when all integrity checks pass and 1 on any failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = verify_artifacts(
            artifacts_dir=args.artifacts_dir,
            schemas_path=args.schemas_path,
            test_jsonl=args.test_jsonl,
            manifest_path=args.manifest_path,
            require_real_gpu=bool(args.require_real_gpu),
        )
    except (FileNotFoundError, ValueError, ValidationError, SchemaError, OSError) as exc:
        print(f"[verify_artifacts] FAILED: {exc}", file=sys.stderr)
        return 1

    print(
        f"[verify_artifacts] OK ({summary['mode']}): "
        f"samples={summary['sample_count']}, "
        f"is_placeholder={summary['is_placeholder']}, "
        f"ft_schema_valid={summary['finetuned_schema_valid_pct']}%, "
        f"ft_exact_match={summary['finetuned_exact_call_match_pct']}%, "
        f"sha256={summary['test_set_sha256'][:12]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
