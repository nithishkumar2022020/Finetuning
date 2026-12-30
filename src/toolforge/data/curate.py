"""Streaming Hugging Face dataset curator, Draft 2020-12 validator, and split writer."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from toolforge.config import (
    BASE_MODEL_ID,
    DATA_SEED,
    MAX_PROMPT_TOKEN_BUDGET,
    PROCESSED_DATA_DIR,
    SCHEMAS_PATH,
    SLICE_NAMES,
    TEST_SLICE_QUOTAS,
    TRAIN_SLICE_QUOTAS,
    VAL_SLICE_QUOTAS,
)
from toolforge.data.canonicalize import (
    canonicalize_sample_tools_and_calls,
    validate_calls_against_tools,
)
from toolforge.data.dedup_and_split import (
    classify_slice,
    compute_sample_sha256,
    compute_template_fingerprint,
    deduplicate_samples,
    stratified_cluster_disjoint_split,
)
from toolforge.data.leakage import assert_zero_leakage
from toolforge.data.parsers import (
    RawCandidate,
    parse_glaive_row,
    parse_hermes_row,
    parse_toolace_row,
    parse_xlam_irrelevance_row,
)
from toolforge.prompts import build_messages, render_chatml

TOOLACE_DATASET_ID = "Team-ACE/ToolACE"
GLAIVE_DATASET_ID = "glaiveai/glaive-function-calling-v2"
XLAM_DATASET_ID = "MadeAgents/xlam-irrelevance-7.5k"
HERMES_DATASET_ID = "NousResearch/hermes-function-calling-v1"

CONSERVATIVE_BYTES_PER_TOKEN = 3.2


def load_curation_tokenizer(
    model_id: str = BASE_MODEL_ID,
    *,
    offline: bool = False,
) -> Any | None:
    """Load Qwen2.5 fast tokenizer once if available, else return None for byte estimation."""
    if offline:
        return None
    try:  # pragma: no cover - network/cache dependent
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_id, use_fast=True)
    except Exception:  # pragma: no cover - graceful offline fallback
        return None


def count_chatml_tokens(chatml_text: str, tokenizer: Any | None = None) -> int:
    """Count rendered ChatML tokens via fast tokenizer or conservative UTF-8 byte estimator."""
    if tokenizer is not None:
        token_ids = tokenizer.encode(chatml_text, add_special_tokens=False)
        return len(token_ids)
    utf8_len = len(chatml_text.encode("utf-8"))
    return math.ceil(utf8_len / CONSERVATIVE_BYTES_PER_TOKEN)


def normalize_candidate(
    candidate: RawCandidate,
    *,
    tokenizer: Any | None = None,
    max_tokens: int = MAX_PROMPT_TOKEN_BUDGET,
) -> dict[str, Any] | None:
    """Canonicalize, self-validate, token-gate, and slice-classify a single RawCandidate."""
    user_query = candidate.user_query.strip()
    if not (1 <= len(user_query) <= 8192):
        return None

    if candidate.already_canonical:
        canon_tools, canon_calls = candidate.tools, candidate.expected_calls
    else:
        canon_pair = canonicalize_sample_tools_and_calls(
            candidate.tools,
            candidate.expected_calls,
        )
        if canon_pair is None:
            return None
        canon_tools, canon_calls = canon_pair

        is_valid, _errors = validate_calls_against_tools(canon_calls, canon_tools)
        if not is_valid:
            return None

    slice_name = classify_slice(canon_tools, canon_calls)
    if slice_name is None:
        return None

    messages = build_messages(user_query, canon_tools, canon_calls)
    chatml_text = render_chatml(
        messages,
        add_generation_prompt=False,
        tokenizer=None,
    )
    if count_chatml_tokens(chatml_text, tokenizer=tokenizer) > max_tokens:
        return None

    return {
        "slice": slice_name,
        "source_dataset": candidate.source_dataset,
        "source_row_id": str(candidate.source_row_id),
        "user_query": user_query,
        "tools": canon_tools,
        "expected_calls": canon_calls,
        "template_fingerprint": compute_template_fingerprint(user_query, canon_tools),
        "sha256": compute_sample_sha256(user_query, canon_tools, canon_calls),
    }


def build_dataset_sample_validator(schemas_path: Path = SCHEMAS_PATH) -> Draft202012Validator:
    """Construct Draft 2020-12 validator anchored at schemas.json#/$defs/DatasetSample."""
    schemas = json.loads(schemas_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schemas)
    schema_id = str(schemas["$id"])
    resource = Resource.from_contents(schemas, default_specification=DRAFT202012)
    registry: Registry[Any] = Registry().with_resource(schema_id, resource)
    return Draft202012Validator(
        {"$ref": f"{schema_id}#/$defs/DatasetSample"},
        registry=registry,
    )


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> str:
    """Write compact RFC 8259 UTF-8 JSONL (allow_nan=False) and return exact file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        for record in records
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slice_distribution(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(s["slice"]) for s in samples)
    return {slice_name: counts.get(slice_name, 0) for slice_name in SLICE_NAMES}


def _source_distribution(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(s["source_dataset"]) for s in samples)
    return {ds: counts[ds] for ds in sorted(counts)}


def _required_totals(
    test_quotas: dict[str, int],
    val_quotas: dict[str, int],
    train_quotas: dict[str, int],
) -> dict[str, int]:
    return {
        s: test_quotas.get(s, 0) + val_quotas.get(s, 0) + train_quotas.get(s, 0)
        for s in SLICE_NAMES
    }


def _open_fast_hf_stream(  # pragma: no cover - live HF Hub helper
    dataset_id: str,
    config_name: str | None = None,
) -> Iterable[Any]:
    """Open a streaming HF dataset preferring auto-converted Parquet shards for instant range reads."""
    from datasets import load_dataset

    try:
        ds = (
            load_dataset(
                dataset_id,
                config_name,
                split="train",
                streaming=True,
                revision="refs/convert/parquet",
            )
            if config_name is not None
            else load_dataset(
                dataset_id,
                split="train",
                streaming=True,
                revision="refs/convert/parquet",
            )
        )
        iterator = iter(ds)
        first_row = next(iterator)
        return itertools.chain([first_row], iterator)
    except Exception:
        return (
            load_dataset(dataset_id, config_name, split="train", streaming=True)
            if config_name is not None
            else load_dataset(dataset_id, split="train", streaming=True)
        )


def _stream_hf_pool(  # pragma: no cover - live network HF streaming executed once by lead
    *,
    tokenizer: Any | None,
    max_tokens: int,
    required_by_slice: dict[str, int],
    max_toolace_rows: int = 11_500,
    max_glaive_rows: int = 18_000,
    max_xlam_rows: int = 7_500,
    max_hermes_rows: int = 15_000,
) -> list[dict[str, Any]]:
    """Stream ungated HF datasets into normalized candidate records with Hermes fallback."""
    collected: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    slice_counts: Counter[str] = Counter()
    slice_fps: dict[str, set[str]] = {s: set() for s in SLICE_NAMES}
    stream_failed = False

    def _record_sample(norm: dict[str, Any] | None) -> str | None:
        if norm is None:
            return None
        serialized = json.dumps(norm, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(serialized.encode("utf-8")) > 2_900:
            return None
        sha = str(norm["sha256"])
        if sha in seen_shas:
            return None
        seen_shas.add(sha)
        s_name = str(norm["slice"])
        collected.append(norm)
        slice_counts[s_name] += 1
        slice_fps[s_name].add(str(norm["template_fingerprint"]))
        return s_name

    # 1. Stream Team-ACE/ToolACE (parallel_calls + multi_tool_selection)
    try:
        toolace_stream = _open_fast_hf_stream(TOOLACE_DATASET_ID)
        for idx, row in enumerate(toolace_stream):
            if idx >= max_toolace_rows:
                break
            if (
                slice_counts["parallel_calls"] >= 900
                and len(slice_fps["parallel_calls"]) >= 720
                and slice_counts["multi_tool_selection"] >= 1_000
                and len(slice_fps["multi_tool_selection"]) >= 820
            ):
                break
            cand = parse_toolace_row(dict(row), idx)
            if cand is None:
                continue
            _record_sample(normalize_candidate(cand, tokenizer=tokenizer, max_tokens=max_tokens))
        print(
            f"[curate] {TOOLACE_DATASET_ID} complete: slices={dict(slice_counts)}",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"[curate] WARNING: {TOOLACE_DATASET_ID} stream failed: {exc}", file=sys.stderr)
        stream_failed = True

    # 2. Stream glaiveai/glaive-function-calling-v2 (single_tool + multi_tool + abstention)
    glaive_single = 0
    glaive_multi = 0
    glaive_abstention = 0
    try:
        glaive_stream = _open_fast_hf_stream(GLAIVE_DATASET_ID)
        for idx, row in enumerate(glaive_stream):
            if idx >= max_glaive_rows:
                break
            if (
                glaive_single >= 1_100
                and len(slice_fps["single_tool"]) >= 800
                and slice_counts["multi_tool_selection"] >= 1_100
                and glaive_abstention >= 180
            ):
                break

            cand = parse_glaive_row(dict(row), idx)
            if cand is None:
                continue

            # Skip excess single_tool normalization once generous target is met
            if (
                len(cand.tools) == 1
                and len(cand.expected_calls) == 1
                and glaive_single >= 1_400
                and len(slice_fps["single_tool"]) >= 900
            ):
                continue

            added_slice = _record_sample(
                normalize_candidate(cand, tokenizer=tokenizer, max_tokens=max_tokens)
            )
            if added_slice == "single_tool":
                glaive_single += 1
            elif added_slice == "multi_tool_selection":
                glaive_multi += 1
            elif added_slice == "abstention":
                glaive_abstention += 1
        print(
            f"[curate] {GLAIVE_DATASET_ID} complete: "
            f"single={glaive_single}, multi={glaive_multi}, abs={glaive_abstention}",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"[curate] WARNING: {GLAIVE_DATASET_ID} stream failed: {exc}", file=sys.stderr)
        stream_failed = True

    # 3. Stream MadeAgents/xlam-irrelevance-7.5k (hard multi-tool abstentions)
    xlam_abstention = 0
    try:
        xlam_stream = _open_fast_hf_stream(XLAM_DATASET_ID)
        for idx, row in enumerate(xlam_stream):
            if idx >= max_xlam_rows:
                break
            if xlam_abstention >= 1_200 and len(slice_fps["abstention"]) >= 850:
                break
            cand = parse_xlam_irrelevance_row(dict(row), idx)
            if cand is None:
                continue
            added_slice = _record_sample(
                normalize_candidate(cand, tokenizer=tokenizer, max_tokens=max_tokens)
            )
            if added_slice == "abstention":
                xlam_abstention += 1
        print(
            f"[curate] {XLAM_DATASET_ID} complete: abs={xlam_abstention}",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"[curate] WARNING: {XLAM_DATASET_ID} stream failed: {exc}", file=sys.stderr)
        stream_failed = True

    # 4. Fallback / top-up via NousResearch/hermes-function-calling-v1 if needed
    needs_topup = stream_failed or any(
        slice_counts[s] < required_by_slice[s] + 80
        or len(slice_fps[s]) < min(required_by_slice[s], 120)
        for s in SLICE_NAMES
    )
    if needs_topup:
        try:
            hermes_stream = _open_fast_hf_stream(
                HERMES_DATASET_ID,
                "func_calling_singleturn",
            )
            for idx, row in enumerate(hermes_stream):
                if idx >= max_hermes_rows:
                    break
                if all(
                    slice_counts[s] >= required_by_slice[s] + 120 for s in SLICE_NAMES
                ):
                    break
                cand = parse_hermes_row(dict(row), idx)
                if cand is None:
                    continue
                _record_sample(
                    normalize_candidate(cand, tokenizer=tokenizer, max_tokens=max_tokens)
                )
        except Exception as exc:
            print(f"[curate] WARNING: {HERMES_DATASET_ID} fallback failed: {exc}", file=sys.stderr)

    return collected


def curate_datasets(
    output_dir: Path = PROCESSED_DATA_DIR,
    *,
    seed: int = DATA_SEED,
    schemas_path: Path = SCHEMAS_PATH,
    max_tokens: int = MAX_PROMPT_TOKEN_BUDGET,
    offline_tokenizer: bool = False,
    tokenizer_model: str = BASE_MODEL_ID,
    candidates: Iterable[RawCandidate] | None = None,
    test_quotas: dict[str, int] | None = None,
    val_quotas: dict[str, int] | None = None,
    train_quotas: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Curate, validate, split, leak-audit, and write train_2500, val_150, test_50 + manifest."""
    req_test = dict(TEST_SLICE_QUOTAS) if test_quotas is None else dict(test_quotas)
    req_val = dict(VAL_SLICE_QUOTAS) if val_quotas is None else dict(val_quotas)
    req_train = dict(TRAIN_SLICE_QUOTAS) if train_quotas is None else dict(train_quotas)

    validator = build_dataset_sample_validator(schemas_path)
    tokenizer = load_curation_tokenizer(tokenizer_model, offline=offline_tokenizer)

    if candidates is not None:
        normalized_pool: list[dict[str, Any]] = []
        for cand in candidates:
            norm = normalize_candidate(cand, tokenizer=tokenizer, max_tokens=max_tokens)
            if norm is not None:
                normalized_pool.append(norm)
    else:  # pragma: no cover - live streaming path
        required_totals = _required_totals(req_test, req_val, req_train)
        normalized_pool = _stream_hf_pool(
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            required_by_slice=required_totals,
        )

    deduped_pool = deduplicate_samples(normalized_pool)
    train_samples, val_samples, test_samples = stratified_cluster_disjoint_split(
        deduped_pool,
        seed=seed,
        test_quotas=req_test,
        val_quotas=req_val,
        train_quotas=req_train,
    )

    for split_name, split_records in (
        ("test_50", test_samples),
        ("val_150", val_samples),
        ("train_2500", train_samples),
    ):
        for record in split_records:
            validator.validate(record)
        if not split_records and sum(
            req_test.values()
            if split_name == "test_50"
            else req_val.values()
            if split_name == "val_150"
            else req_train.values()
        ) > 0:  # pragma: no cover
            raise ValueError(f"Curated split {split_name} is unexpectedly empty.")

    leakage_audit = assert_zero_leakage(train_samples, val_samples, test_samples)

    output_dir.mkdir(parents=True, exist_ok=True)
    test_path = output_dir / "test_50.jsonl"
    val_path = output_dir / "val_150.jsonl"
    train_path = output_dir / "train_2500.jsonl"

    test_set_sha256 = write_jsonl_atomic(test_path, test_samples)
    val_sha256 = write_jsonl_atomic(val_path, val_samples)
    train_sha256 = write_jsonl_atomic(train_path, train_samples)

    manifest: dict[str, Any] = {
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "test_set_sha256": test_set_sha256,
        "val_sha256": val_sha256,
        "train_sha256": train_sha256,
        "counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "slice_counts": {
            "train": _slice_distribution(train_samples),
            "val": _slice_distribution(val_samples),
            "test": _slice_distribution(test_samples),
        },
        "source_counts": {
            "train": _source_distribution(train_samples),
            "val": _source_distribution(val_samples),
            "test": _source_distribution(test_samples),
        },
        "leakage_audit": leakage_audit,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m toolforge.data.curate",
        description="Curate and freeze ToolForge train_2500, val_150, and test_50 JSONL splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Destination directory for JSONL splits and manifest.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DATA_SEED,
        help="Deterministic cluster-shuffle seed (default: 42).",
    )
    parser.add_argument(
        "--schemas-path",
        type=Path,
        default=SCHEMAS_PATH,
        help="Path to Draft 2020-12 schemas.json contract registry.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_PROMPT_TOKEN_BUDGET,
        help="Maximum ChatML sequence token budget (default: 1792).",
    )
    parser.add_argument(
        "--offline-tokenizer",
        action="store_true",
        help="Use deterministic UTF-8 byte-based token estimator without HF network fetch.",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default=BASE_MODEL_ID,
        help="Hugging Face tokenizer ID for exact ChatML token counting.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset curation."""
    args = build_arg_parser().parse_args(argv)
    try:
        manifest = curate_datasets(
            output_dir=args.output_dir,
            seed=args.seed,
            schemas_path=args.schemas_path,
            max_tokens=args.max_tokens,
            offline_tokenizer=args.offline_tokenizer,
            tokenizer_model=args.tokenizer_model,
        )
    except Exception as exc:
        print(f"[curate] ERROR: {exc}", file=sys.stderr)
        return 1

    summary = {
        "output_dir": str(args.output_dir),
        "counts": manifest["counts"],
        "slice_counts": manifest["slice_counts"],
        "test_set_sha256": manifest["test_set_sha256"],
        "val_sha256": manifest["val_sha256"],
        "train_sha256": manifest["train_sha256"],
        "zero_leakage": manifest["leakage_audit"]["zero_leakage"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CONSERVATIVE_BYTES_PER_TOKEN",
    "GLAIVE_DATASET_ID",
    "HERMES_DATASET_ID",
    "TOOLACE_DATASET_ID",
    "XLAM_DATASET_ID",
    "build_arg_parser",
    "build_dataset_sample_validator",
    "count_chatml_tokens",
    "curate_datasets",
    "load_curation_tokenizer",
    "main",
    "normalize_candidate",
    "write_jsonl_atomic",
]
