"""Cross-split SHA-256 and structural template_fingerprint zero-leakage auditor."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from toolforge.config import PROCESSED_DATA_DIR
from toolforge.data.dedup_and_split import (
    compute_sample_sha256,
    compute_template_fingerprint,
)


def _reject_nonstandard_constants(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {constant!r}")


def _extract_hashes(sample: dict[str, Any]) -> tuple[str, str]:
    sha = sample.get("sha256")
    if not (isinstance(sha, str) and len(sha) == 64):
        sha = compute_sample_sha256(
            str(sample["user_query"]),
            list(sample["tools"]),
            list(sample["expected_calls"]),
        )

    fp = sample.get("template_fingerprint")
    if not (isinstance(fp, str) and len(fp) == 64):
        fp = compute_template_fingerprint(
            str(sample["user_query"]),
            list(sample["tools"]),
        )
    return sha, fp


def _duplicate_items(items: list[str]) -> list[str]:
    counts = Counter(items)
    return sorted(item for item, count in counts.items() if count > 1)


def audit_split_leakage(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit within-split duplicate SHA-256s and cross-split SHA-256 / fingerprint leakage."""
    train_pairs = [_extract_hashes(s) for s in train_samples]
    val_pairs = [_extract_hashes(s) for s in val_samples]
    test_pairs = [_extract_hashes(s) for s in test_samples]

    train_shas = [sha for sha, _ in train_pairs]
    val_shas = [sha for sha, _ in val_pairs]
    test_shas = [sha for sha, _ in test_pairs]

    dup_train = _duplicate_items(train_shas)
    dup_val = _duplicate_items(val_shas)
    dup_test = _duplicate_items(test_shas)
    within_dup_count = len(dup_train) + len(dup_val) + len(dup_test)

    train_sha_set = set(train_shas)
    val_sha_set = set(val_shas)
    test_sha_set = set(test_shas)

    sha_train_val = sorted(train_sha_set & val_sha_set)
    sha_train_test = sorted(train_sha_set & test_sha_set)
    sha_val_test = sorted(val_sha_set & test_sha_set)
    cross_sha_union = set(sha_train_val) | set(sha_train_test) | set(sha_val_test)

    train_fp_set = {fp for _, fp in train_pairs}
    val_fp_set = {fp for _, fp in val_pairs}
    test_fp_set = {fp for _, fp in test_pairs}

    fp_train_val = sorted(train_fp_set & val_fp_set)
    fp_train_test = sorted(train_fp_set & test_fp_set)
    fp_val_test = sorted(val_fp_set & test_fp_set)
    cross_fp_union = set(fp_train_val) | set(fp_train_test) | set(fp_val_test)

    zero_leakage = (
        within_dup_count == 0
        and len(cross_sha_union) == 0
        and len(cross_fp_union) == 0
    )

    return {
        "zero_leakage": zero_leakage,
        "passed": zero_leakage,
        "split_counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "unique_sha256_counts": {
            "train": len(train_sha_set),
            "val": len(val_sha_set),
            "test": len(test_sha_set),
        },
        "unique_fingerprint_counts": {
            "train": len(train_fp_set),
            "val": len(val_fp_set),
            "test": len(test_fp_set),
        },
        "within_split_duplicate_count": within_dup_count,
        "within_split_duplicate_sha256": {
            "train": dup_train,
            "val": dup_val,
            "test": dup_test,
        },
        "cross_split_sha256_overlap_count": len(cross_sha_union),
        "train_val_sha256_overlap": sha_train_val,
        "train_test_sha256_overlap": sha_train_test,
        "val_test_sha256_overlap": sha_val_test,
        "cross_split_fingerprint_overlap_count": len(cross_fp_union),
        "train_val_fingerprint_overlap": fp_train_val,
        "train_test_fingerprint_overlap": fp_train_test,
        "val_test_fingerprint_overlap": fp_val_test,
    }


def assert_zero_leakage(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit splits and raise ValueError if any duplicate SHA-256 or shared fingerprint exists."""
    report = audit_split_leakage(train_samples, val_samples, test_samples)
    if report["zero_leakage"]:
        return report

    violations: list[str] = []
    if report["within_split_duplicate_count"] > 0:
        violations.append(
            f"within-split duplicate sha256s={report['within_split_duplicate_sha256']}"
        )
    if report["cross_split_sha256_overlap_count"] > 0:
        violations.append(
            "cross-split sha256 overlap ("
            f"train&val={len(report['train_val_sha256_overlap'])}, "
            f"train&test={len(report['train_test_sha256_overlap'])}, "
            f"val&test={len(report['val_test_sha256_overlap'])})"
        )
    if report["cross_split_fingerprint_overlap_count"] > 0:
        violations.append(
            "cross-split template_fingerprint overlap ("
            f"train&val={len(report['train_val_fingerprint_overlap'])}, "
            f"train&test={len(report['train_test_fingerprint_overlap'])}, "
            f"val&test={len(report['val_test_fingerprint_overlap'])})"
        )
    raise ValueError(f"Split leakage audit failed: {'; '.join(violations)}")


def load_jsonl_samples(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL split file strictly rejecting NaN/Infinity constants."""
    if not path.is_file():
        raise FileNotFoundError(f"Split JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped, parse_constant=_reject_nonstandard_constants)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_num}")
            records.append(parsed)
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m toolforge.data.leakage",
        description="Audit ToolForge train/val/test splits for zero content or template leakage.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory containing train_2500.jsonl, val_150.jsonl, and test_50.jsonl.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint verifying zero split leakage across processed JSONL artifacts."""
    args = build_arg_parser().parse_args(argv)
    data_dir: Path = args.data_dir

    try:
        train_samples = load_jsonl_samples(data_dir / "train_2500.jsonl")
        val_samples = load_jsonl_samples(data_dir / "val_150.jsonl")
        test_samples = load_jsonl_samples(data_dir / "test_50.jsonl")
        report = assert_zero_leakage(train_samples, val_samples, test_samples)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[leakage] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "assert_zero_leakage",
    "audit_split_leakage",
    "build_arg_parser",
    "load_jsonl_samples",
    "main",
]
