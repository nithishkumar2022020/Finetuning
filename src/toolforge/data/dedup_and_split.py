"""Deterministic SHA-256 deduplication and cluster-disjoint stratified dataset splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from typing import Any

from toolforge.config import (
    DATA_SEED,
    SLICE_NAMES,
    TEST_SLICE_QUOTAS,
    TRAIN_SLICE_QUOTAS,
    VAL_SLICE_QUOTAS,
)

DEFAULT_TEST_QUOTAS: dict[str, int] = dict(TEST_SLICE_QUOTAS)
DEFAULT_VAL_QUOTAS: dict[str, int] = dict(VAL_SLICE_QUOTAS)
DEFAULT_TRAIN_QUOTAS: dict[str, int] = dict(TRAIN_SLICE_QUOTAS)

_QUOTED_STR_RE = re.compile(r"(['\"])(?:(?=(\\?))\2.)*?\1")
_NUMERIC_LITERAL_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")

XLAM_DATASET_ID = "MadeAgents/xlam-irrelevance-7.5k"
GLAIVE_DATASET_ID = "glaiveai/glaive-function-calling-v2"


def compute_sample_sha256(
    user_query: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
) -> str:
    """Compute canonical SHA-256 content digest over query, tools, and expected calls."""
    payload = {
        "user_query": " ".join(user_query.strip().split()),
        "tools": tools,
        "expected_calls": expected_calls,
    }
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_template_fingerprint(
    user_query: str,
    tools: list[dict[str, Any]],
) -> str:
    """Compute structural anti-leakage fingerprint over toolset signature and query skeleton."""
    tool_sig = "|".join(sorted(str(t["name"]) for t in tools))
    q_norm = user_query.lower().strip()
    q_norm = _QUOTED_STR_RE.sub("<STR>", q_norm)
    q_norm = _NUMERIC_LITERAL_RE.sub("<NUM>", q_norm)
    q_norm = _WHITESPACE_RE.sub(" ", q_norm)
    skeleton_tokens = q_norm.split()[:10]
    fingerprint_input = f"{tool_sig}::{' '.join(skeleton_tokens)}"
    return hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest()


def classify_slice(
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
) -> str | None:
    """Classify a candidate sample into one of the 4 strict ToolForge evaluation slices."""
    num_tools = len(tools)
    num_calls = len(expected_calls)

    if num_tools == 1 and num_calls == 1:
        return "single_tool"
    if 4 <= num_tools <= 8 and num_calls == 1:
        return "multi_tool_selection"
    if 1 <= num_tools <= 8 and 2 <= num_calls <= 16:
        return "parallel_calls"
    if 3 <= num_tools <= 8 and num_calls == 0:
        return "abstention"
    return None


def _natural_row_id_key(raw_row_id: str) -> tuple[tuple[int, int | str], ...]:
    parts = _NATURAL_SPLIT_RE.split(raw_row_id)
    key_parts: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key_parts.append((0, int(part)))
        else:
            key_parts.append((1, part))
    return tuple(key_parts)


def _sample_sort_key(sample: dict[str, Any]) -> tuple[str, tuple[tuple[int, int | str], ...], str]:
    dataset = str(sample.get("source_dataset", ""))
    row_id = str(sample.get("source_row_id", ""))
    return (dataset, _natural_row_id_key(row_id), row_id)


def deduplicate_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort candidates by (source_dataset, source_row_id) and drop SHA-256 duplicates."""
    ordered = sorted(samples, key=_sample_sort_key)
    seen_shas: set[str] = set()
    deduped: list[dict[str, Any]] = []

    for sample in ordered:
        user_query = str(sample["user_query"]).strip()
        tools = list(sample["tools"])
        expected_calls = list(sample["expected_calls"])

        existing_sha = sample.get("sha256")
        sha = (
            existing_sha
            if isinstance(existing_sha, str) and len(existing_sha) == 64
            else compute_sample_sha256(user_query, tools, expected_calls)
        )
        if sha in seen_shas:
            continue
        seen_shas.add(sha)

        existing_fp = sample.get("template_fingerprint")
        fp = (
            existing_fp
            if isinstance(existing_fp, str) and len(existing_fp) == 64
            else compute_template_fingerprint(user_query, tools)
        )

        record = dict(sample)
        record["user_query"] = user_query
        record["sha256"] = sha
        record["template_fingerprint"] = fp
        if record.get("slice") not in SLICE_NAMES:
            inferred_slice = classify_slice(tools, expected_calls)
            if inferred_slice is not None:
                record["slice"] = inferred_slice
        deduped.append(record)

    return deduped


def _toolset_signature(sample: dict[str, Any]) -> frozenset[str]:
    return frozenset(str(t["name"]) for t in sample["tools"])


def _fill_clusters_into_split(
    *,
    target_split: str,
    quota: int,
    candidate_fps: list[str],
    slice_clusters: dict[str, list[dict[str, Any]]],
    assigned_split_by_fingerprint: dict[str, str],
    used_shas: set[str],
    selected: list[dict[str, Any]],
    max_preferred_cluster_size: int | None = None,
    allow_prefix_truncation: bool = True,
) -> None:
    """Greedily allocate disjoint template_fingerprint clusters up to quota."""
    if len(selected) >= quota:
        return

    # Pass A: Consume unused samples from fingerprints already locked to target_split
    for fp in candidate_fps:
        if len(selected) >= quota:
            return
        if assigned_split_by_fingerprint.get(fp) != target_split:
            continue
        unused = [s for s in slice_clusters.get(fp, []) if s["sha256"] not in used_shas]
        remaining = quota - len(selected)
        for sample in unused[:remaining]:
            selected.append(sample)
            used_shas.add(sample["sha256"])

    # Pass B: Prefer smaller fitting unassigned clusters when max_preferred_cluster_size is set
    if max_preferred_cluster_size is not None and len(selected) < quota:
        for fp in candidate_fps:
            if len(selected) >= quota:
                return
            if fp in assigned_split_by_fingerprint:
                continue
            unused = [s for s in slice_clusters.get(fp, []) if s["sha256"] not in used_shas]
            remaining = quota - len(selected)
            if 0 < len(unused) <= min(remaining, max_preferred_cluster_size):
                assigned_split_by_fingerprint[fp] = target_split
                for sample in unused:
                    selected.append(sample)
                    used_shas.add(sample["sha256"])

    # Pass C: Any unassigned cluster that fits completely within remaining quota
    for fp in candidate_fps:
        if len(selected) >= quota:
            return
        if fp in assigned_split_by_fingerprint:
            continue
        unused = [s for s in slice_clusters.get(fp, []) if s["sha256"] not in used_shas]
        remaining = quota - len(selected)
        if 0 < len(unused) <= remaining:
            assigned_split_by_fingerprint[fp] = target_split
            for sample in unused:
                selected.append(sample)
                used_shas.add(sample["sha256"])

    # Pass D: If still short, take a prefix from an unassigned cluster and lock its entire fp
    if allow_prefix_truncation and len(selected) < quota:
        for fp in candidate_fps:
            if len(selected) >= quota:
                return
            if fp in assigned_split_by_fingerprint:
                continue
            unused = [s for s in slice_clusters.get(fp, []) if s["sha256"] not in used_shas]
            if not unused:
                continue
            remaining = quota - len(selected)
            assigned_split_by_fingerprint[fp] = target_split
            for sample in unused[:remaining]:
                selected.append(sample)
                used_shas.add(sample["sha256"])


def _format_dataset_sample(sample: dict[str, Any], sample_id: str) -> dict[str, Any]:
    """Emit strict DatasetSample dictionary conforming to schemas.json."""
    user_query = str(sample["user_query"]).strip()
    tools = list(sample["tools"])
    expected_calls = list(sample["expected_calls"])
    return {
        "id": sample_id,
        "slice": str(sample["slice"]),
        "source_dataset": str(sample["source_dataset"]),
        "source_row_id": str(sample["source_row_id"]),
        "user_query": user_query,
        "tools": tools,
        "expected_calls": expected_calls,
        "template_fingerprint": compute_template_fingerprint(user_query, tools),
        "sha256": compute_sample_sha256(user_query, tools, expected_calls),
    }


def stratified_cluster_disjoint_split(
    samples: list[dict[str, Any]],
    seed: int = DATA_SEED,
    test_quotas: dict[str, int] | None = None,
    val_quotas: dict[str, int] | None = None,
    train_quotas: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition samples into (train_samples, val_samples, test_samples) with zero leakage.

    Enforces a global template_fingerprint -> split lock across all 4 slices so no two
    splits ever share a template_fingerprint or content sha256.
    """
    req_test = DEFAULT_TEST_QUOTAS if test_quotas is None else dict(test_quotas)
    req_val = DEFAULT_VAL_QUOTAS if val_quotas is None else dict(val_quotas)
    req_train = DEFAULT_TRAIN_QUOTAS if train_quotas is None else dict(train_quotas)

    deduped = deduplicate_samples(samples)
    rng = random.Random(seed)

    global_clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_slice_clusters: dict[str, dict[str, list[dict[str, Any]]]] = {
        s: defaultdict(list) for s in SLICE_NAMES
    }

    for sample in deduped:
        slice_name = sample.get("slice")
        if slice_name not in SLICE_NAMES:
            continue
        fp = str(sample["template_fingerprint"])
        global_clusters[fp].append(sample)
        by_slice_clusters[slice_name][fp].append(sample)

    assigned_split_by_fingerprint: dict[str, str] = {}
    used_shas: set[str] = set()
    seen_test_toolsets: set[frozenset[str]] = set()

    raw_test: list[dict[str, Any]] = []
    raw_val: list[dict[str, Any]] = []
    raw_train: list[dict[str, Any]] = []

    # 1. Allocate TEST first: prefer 1-sample clusters with distinct toolsets
    for slice_name in SLICE_NAMES:
        quota = req_test.get(slice_name, 0)
        if quota <= 0:
            continue

        slice_map = by_slice_clusters[slice_name]
        fps = list(slice_map.keys())
        rng.shuffle(fps)
        selected_slice: list[dict[str, Any]] = []

        # Tier 1: Globally 1-sample unassigned clusters with unseen toolsets
        for fp in fps:
            if len(selected_slice) >= quota:
                break
            if fp in assigned_split_by_fingerprint or len(global_clusters[fp]) != 1:
                continue
            candidate = slice_map[fp][0]
            ts = _toolset_signature(candidate)
            if ts in seen_test_toolsets:
                continue
            assigned_split_by_fingerprint[fp] = "test"
            seen_test_toolsets.add(ts)
            used_shas.add(candidate["sha256"])
            selected_slice.append(candidate)

        # Tier 2: Unassigned multi-sample clusters with unseen toolset (take 1, lock entire fp)
        if len(selected_slice) < quota:
            for fp in fps:
                if len(selected_slice) >= quota:
                    break
                if fp in assigned_split_by_fingerprint:
                    continue
                chosen = next(
                    (
                        s
                        for s in slice_map[fp]
                        if s["sha256"] not in used_shas
                        and _toolset_signature(s) not in seen_test_toolsets
                    ),
                    None,
                )
                if chosen is None:
                    continue
                assigned_split_by_fingerprint[fp] = "test"
                seen_test_toolsets.add(_toolset_signature(chosen))
                used_shas.add(chosen["sha256"])
                selected_slice.append(chosen)

        # Tier 3: Fallback if toolsets repeat in compact test pools (still strictly fp-disjoint)
        if len(selected_slice) < quota:
            _fill_clusters_into_split(
                target_split="test",
                quota=quota,
                candidate_fps=fps,
                slice_clusters=slice_map,
                assigned_split_by_fingerprint=assigned_split_by_fingerprint,
                used_shas=used_shas,
                selected=selected_slice,
                max_preferred_cluster_size=1,
                allow_prefix_truncation=True,
            )

        if len(selected_slice) < quota:
            raise ValueError(
                f"Insufficient disjoint candidates for test slice '{slice_name}': "
                f"required {quota}, allocated {len(selected_slice)}."
            )
        raw_test.extend(selected_slice)

    # 2. Allocate VAL second: disjoint clusters preferring diverse sizes <= 4 first
    for slice_name in SLICE_NAMES:
        quota = req_val.get(slice_name, 0)
        if quota <= 0:
            continue

        slice_map = by_slice_clusters[slice_name]
        fps = [
            fp
            for fp in slice_map
            if assigned_split_by_fingerprint.get(fp) in (None, "val")
        ]
        rng.shuffle(fps)
        selected_slice = []
        _fill_clusters_into_split(
            target_split="val",
            quota=quota,
            candidate_fps=fps,
            slice_clusters=slice_map,
            assigned_split_by_fingerprint=assigned_split_by_fingerprint,
            used_shas=used_shas,
            selected=selected_slice,
            max_preferred_cluster_size=4,
            allow_prefix_truncation=True,
        )
        if len(selected_slice) < quota:
            raise ValueError(
                f"Insufficient disjoint candidates for val slice '{slice_name}': "
                f"required {quota}, allocated {len(selected_slice)}."
            )
        raw_val.extend(selected_slice)

    # 3. Allocate TRAIN third: exact slice quotas from remaining unassigned fingerprints
    for slice_name in SLICE_NAMES:
        quota = req_train.get(slice_name, 0)
        if quota <= 0:
            continue

        slice_map = by_slice_clusters[slice_name]
        fps = [
            fp
            for fp in slice_map
            if assigned_split_by_fingerprint.get(fp) in (None, "train")
        ]
        rng.shuffle(fps)
        selected_slice = []

        if slice_name == "abstention":
            xlam_target = round(quota * 0.75)
            xlam_fps = [
                fp
                for fp in fps
                if any(s.get("source_dataset") == XLAM_DATASET_ID for s in slice_map[fp])
            ]
            glaive_fps = [
                fp
                for fp in fps
                if fp not in set(xlam_fps)
                and any(s.get("source_dataset") == GLAIVE_DATASET_ID for s in slice_map[fp])
            ]

            xlam_selected: list[dict[str, Any]] = []
            _fill_clusters_into_split(
                target_split="train",
                quota=xlam_target,
                candidate_fps=xlam_fps,
                slice_clusters=slice_map,
                assigned_split_by_fingerprint=assigned_split_by_fingerprint,
                used_shas=used_shas,
                selected=xlam_selected,
                max_preferred_cluster_size=8,
                allow_prefix_truncation=True,
            )
            selected_slice.extend(xlam_selected)

            glaive_budget = quota - len(selected_slice)
            glaive_selected: list[dict[str, Any]] = []
            _fill_clusters_into_split(
                target_split="train",
                quota=glaive_budget,
                candidate_fps=glaive_fps,
                slice_clusters=slice_map,
                assigned_split_by_fingerprint=assigned_split_by_fingerprint,
                used_shas=used_shas,
                selected=glaive_selected,
                max_preferred_cluster_size=8,
                allow_prefix_truncation=True,
            )
            selected_slice.extend(glaive_selected)

        # Fill remaining quota across all eligible unassigned/train-locked clusters
        _fill_clusters_into_split(
            target_split="train",
            quota=quota,
            candidate_fps=fps,
            slice_clusters=slice_map,
            assigned_split_by_fingerprint=assigned_split_by_fingerprint,
            used_shas=used_shas,
            selected=selected_slice,
            max_preferred_cluster_size=12,
            allow_prefix_truncation=True,
        )

        if len(selected_slice) < quota:
            raise ValueError(
                f"Insufficient disjoint candidates for train slice '{slice_name}': "
                f"required {quota}, allocated {len(selected_slice)}."
            )
        raw_train.extend(selected_slice)

    # Shuffle train order deterministically so slices are interleaved across batches
    rng.shuffle(raw_train)

    test_samples = [
        _format_dataset_sample(s, f"tf_test_{idx:03d}")
        for idx, s in enumerate(raw_test, start=1)
    ]
    val_samples = [
        _format_dataset_sample(s, f"tf_val_{idx:03d}")
        for idx, s in enumerate(raw_val, start=1)
    ]
    train_samples = [
        _format_dataset_sample(s, f"tf_train_{idx:04d}")
        for idx, s in enumerate(raw_train, start=1)
    ]

    return train_samples, val_samples, test_samples


__all__ = [
    "DEFAULT_TEST_QUOTAS",
    "DEFAULT_TRAIN_QUOTAS",
    "DEFAULT_VAL_QUOTAS",
    "classify_slice",
    "compute_sample_sha256",
    "compute_template_fingerprint",
    "deduplicate_samples",
    "stratified_cluster_disjoint_split",
]
