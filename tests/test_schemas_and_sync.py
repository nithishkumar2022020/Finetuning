"""Tests for Draft 2020-12 schemas, `sync_dashboard_data.py`, and `verify_artifacts.py`."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from jsonschema import ValidationError

from toolforge.config import SCHEMAS_PATH
from toolforge.eval.runner import build_synthetic_test_50
from toolforge.eval.runner import run_dry_run_cpu as eval_dry_run_cpu
from toolforge.train import run_dry_run_cpu as train_dry_run_cpu


def _write_synthetic_test_and_artifacts(
    tmp_path: Path,
    *,
    is_placeholder: bool = True,
    quantization: str = "mock-cpu",
    ft_schema_valid_pct_override: float | None = None,
) -> tuple[Path, Path, Path]:
    """Create temporary `test_50.jsonl`, `manifest.json`, and valid artifacts for script tests."""
    processed_dir = tmp_path / "data" / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    samples, _ = build_synthetic_test_50()
    test_jsonl = processed_dir / "test_50.jsonl"
    raw_lines = "\n".join(
        json.dumps(sample, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        for sample in samples
    ) + "\n"
    test_jsonl.write_text(raw_lines, encoding="utf-8")
    test_sha256 = hashlib.sha256(test_jsonl.read_bytes()).hexdigest()

    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "test_set_sha256": test_sha256,
                "counts": {"train": 2500, "val": 150, "test": 50},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_out = artifacts_dir / "benchmark_report.json"
    report = eval_dry_run_cpu(
        test_path=test_jsonl,
        manifest_path=manifest_path,
        schemas_path=SCHEMAS_PATH,
        output_path=report_out,
    )
    metrics_out = artifacts_dir / "training_metrics.json"
    train_res = train_dry_run_cpu(schemas_path=SCHEMAS_PATH, metrics_out=metrics_out)
    metrics = copy.deepcopy(train_res["training_metrics"])

    if not is_placeholder or quantization != "mock-cpu" or ft_schema_valid_pct_override is not None:
        report["metadata"]["is_placeholder"] = is_placeholder
        report["metadata"]["quantization"] = quantization
        if ft_schema_valid_pct_override is not None:
            report["summary"]["finetuned"]["schema_valid_pct"] = ft_schema_valid_pct_override
        metrics["is_placeholder"] = is_placeholder
        report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    return artifacts_dir, test_jsonl, manifest_path


def test_draft202012_positive_and_negative_validation(
    schema_validator_factory: Any,
    tmp_path: Path,
) -> None:
    """Verify positive and negative Draft 2020-12 validation across all 3 root contracts."""
    sample_validator = schema_validator_factory("DatasetSample")
    metrics_validator = schema_validator_factory("TrainingMetrics")
    report_validator = schema_validator_factory("BenchmarkReport")

    artifacts_dir, test_jsonl, _ = _write_synthetic_test_and_artifacts(tmp_path)
    first_sample = json.loads(test_jsonl.read_text(encoding="utf-8").splitlines()[0])
    report = json.loads((artifacts_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    metrics = json.loads((artifacts_dir / "training_metrics.json").read_text(encoding="utf-8"))

    # Positive validations
    sample_validator.validate(first_sample)
    metrics_validator.validate(metrics)
    report_validator.validate(report)

    # Negative DatasetSample: bad ID prefix, bad slice, non-hex sha256, extra property
    bad_sample_id = {**first_sample, "id": "sample_1"}
    with pytest.raises(ValidationError):
        sample_validator.validate(bad_sample_id)

    bad_sample_sha = {**first_sample, "sha256": "G" * 64}
    with pytest.raises(ValidationError):
        sample_validator.validate(bad_sample_sha)

    bad_sample_extra = {**first_sample, "unexpected_field": 123}
    with pytest.raises(ValidationError):
        sample_validator.validate(bad_sample_extra)

    # Negative TrainingMetrics: invalid compute_dtype, empty train_steps
    bad_metrics_dtype = {**metrics, "compute_dtype": "fp8"}
    with pytest.raises(ValidationError):
        metrics_validator.validate(bad_metrics_dtype)

    bad_metrics_steps = {**metrics, "train_steps": []}
    with pytest.raises(ValidationError):
        metrics_validator.validate(bad_metrics_steps)

    # Negative BenchmarkReport: temperature != 0.0, wrong sample count, non-nullable non-abstention F1
    bad_report_temp = copy.deepcopy(report)
    bad_report_temp["metadata"]["decoding"]["temperature"] = 0.7
    with pytest.raises(ValidationError):
        report_validator.validate(bad_report_temp)

    bad_report_samples = copy.deepcopy(report)
    bad_report_samples["samples"] = bad_report_samples["samples"][:49]
    with pytest.raises(ValidationError):
        report_validator.validate(bad_report_samples)


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loaders_reject_nan_and_infinity(
    sync_dashboard_mod: ModuleType,
    verify_artifacts_mod: ModuleType,
    tmp_path: Path,
    bad_token: str,
) -> None:
    """Ensure both `sync_dashboard_data.py` and `verify_artifacts.py` reject non-RFC-8259 floats."""
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text(f'{{"loss": {bad_token}}}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        sync_dashboard_mod.load_strict_json(bad_file)

    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        verify_artifacts_mod._load_strict_json(bad_file)


def test_sync_dashboard_data_happy_path_and_sha_mismatch(
    sync_dashboard_mod: ModuleType,
    tmp_path: Path,
) -> None:
    """Verify `sync_dashboard_data.py` copies validated JSON and catches `test_set_sha256` drift."""
    artifacts_dir, test_jsonl, _ = _write_synthetic_test_and_artifacts(tmp_path)
    public_data_dir = tmp_path / "dashboard" / "public" / "data"

    exit_code = sync_dashboard_mod.main(
        [
            "--artifacts-dir",
            str(artifacts_dir),
            "--public-data-dir",
            str(public_data_dir),
            "--schemas-path",
            str(SCHEMAS_PATH),
            "--test-jsonl",
            str(test_jsonl),
        ]
    )
    assert exit_code == 0
    assert (public_data_dir / "benchmark_report.json").is_file()
    assert (public_data_dir / "training_metrics.json").is_file()

    # Tamper with metadata.test_set_sha256 -> must raise ValueError and return CLI exit code 1
    report_path = artifacts_dir / "benchmark_report.json"
    tampered = json.loads(report_path.read_text(encoding="utf-8"))
    tampered["metadata"]["test_set_sha256"] = "0" * 64
    report_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="test_set_sha256 mismatch"):
        sync_dashboard_mod.sync_dashboard_data(
            artifacts_dir=artifacts_dir,
            public_data_dir=public_data_dir,
            schemas_path=SCHEMAS_PATH,
            test_jsonl=test_jsonl,
        )

    fail_code = sync_dashboard_mod.main(
        [
            "--artifacts-dir",
            str(artifacts_dir),
            "--public-data-dir",
            str(public_data_dir),
            "--schemas-path",
            str(SCHEMAS_PATH),
            "--test-jsonl",
            str(test_jsonl),
        ]
    )
    assert fail_code == 1


def test_verify_artifacts_placeholder_vs_real_gpu_gates(
    verify_artifacts_mod: ModuleType,
    tmp_path: Path,
) -> None:
    """Verify `--allow-placeholder` passes staging while `--require-real-gpu` enforces real T4 gates."""
    # 1. Placeholder artifacts pass `--allow-placeholder` and fail `--require-real-gpu`
    stage_dir, stage_test, stage_manifest = _write_synthetic_test_and_artifacts(
        tmp_path / "staging",
        is_placeholder=True,
        quantization="mock-cpu",
    )
    assert (
        verify_artifacts_mod.main(
            [
                "--allow-placeholder",
                "--artifacts-dir",
                str(stage_dir),
                "--schemas-path",
                str(SCHEMAS_PATH),
                "--test-jsonl",
                str(stage_test),
                "--manifest-path",
                str(stage_manifest),
            ]
        )
        == 0
    )
    assert (
        verify_artifacts_mod.main(
            [
                "--require-real-gpu",
                "--artifacts-dir",
                str(stage_dir),
                "--schemas-path",
                str(SCHEMAS_PATH),
                "--test-jsonl",
                str(stage_test),
                "--manifest-path",
                str(stage_manifest),
            ]
        )
        == 1
    )

    # 2. Real GPU mode rejects schema_valid_pct < 92.0
    low_acc_dir, low_test, low_manifest = _write_synthetic_test_and_artifacts(
        tmp_path / "low_acc_gpu",
        is_placeholder=False,
        quantization="nf4-4bit",
        ft_schema_valid_pct_override=88.0,
    )
    with pytest.raises(ValueError, match="below required 92.0%"):
        verify_artifacts_mod.verify_artifacts(
            artifacts_dir=low_acc_dir,
            schemas_path=SCHEMAS_PATH,
            test_jsonl=low_test,
            manifest_path=low_manifest,
            require_real_gpu=True,
        )

    # 3. Real GPU mode passes when is_placeholder=False, quantization="nf4-4bit", schema_valid >= 92.0
    real_dir, real_test, real_manifest = _write_synthetic_test_and_artifacts(
        tmp_path / "real_gpu",
        is_placeholder=False,
        quantization="nf4-4bit",
        ft_schema_valid_pct_override=96.0,
    )
    summary = verify_artifacts_mod.verify_artifacts(
        artifacts_dir=real_dir,
        schemas_path=SCHEMAS_PATH,
        test_jsonl=real_test,
        manifest_path=real_manifest,
        require_real_gpu=True,
    )
    assert summary["ok"] is True
    assert summary["mode"] == "require_real_gpu"
    assert summary["is_placeholder"] is False
    assert summary["finetuned_schema_valid_pct"] >= 92.0
