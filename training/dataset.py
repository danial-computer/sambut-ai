"""Manifest-first dataset validation and leakage-safe split assignment."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import INTENT_CLASSES
from data_collector.manifest import MANIFEST_FIELDS, validate_rows


def _class_coverage(rows: list[dict[str, str]], key: str) -> dict[str, set[str]]:
    coverage: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        coverage[row[key]].add(row["class"])
    return coverage


def assign_splits(rows: list[dict[str, str]], *, test_only: bool = False) -> tuple[list[dict[str, str]], str]:
    """Prefer signer-independent; otherwise group by original source within class."""
    validate_rows(rows, test_only=test_only)
    originals = [row for row in rows if row["is_augmented"].lower() != "true"]
    signer_coverage = _class_coverage(originals, "signer_id")
    complete_signers = sorted(
        signer for signer, classes in signer_coverage.items()
        if classes == set(INTENT_CLASSES)
    )
    if len(complete_signers) >= 3:
        test_signer, val_signer = complete_signers[-1], complete_signers[-2]
        protocol = f"signer-independent:test={test_signer};val={val_signer}"
        for row in rows:
            row["split"] = (
                "test" if row["signer_id"] == test_signer
                else "val" if row["signer_id"] == val_signer
                else "train"
            )
    else:
        by_class: dict[str, list[str]] = defaultdict(list)
        for row in originals:
            if row["source_sample_id"] not in by_class[row["class"]]:
                by_class[row["class"]].append(row["source_sample_id"])
        if any(len(by_class[name]) < 3 for name in INTENT_CLASSES):
            counts = {name: len(by_class[name]) for name in INTENT_CLASSES}
            raise ValueError(f"need at least three original source groups per class: {counts}")
        source_split: dict[str, str] = {}
        for name in INTENT_CLASSES:
            ordered = sorted(by_class[name], key=lambda value: hashlib.sha256(value.encode()).hexdigest())
            source_split[ordered[0]] = "test"
            source_split[ordered[1]] = "val"
            for source in ordered[2:]:
                source_split[source] = "train"
        protocol = "source-grouped-within-class;signer-independent=unavailable"
        for row in rows:
            row["split"] = source_split[row["source_sample_id"]]

    assert_no_leakage(rows)
    for split in ("train", "val", "test"):
        classes = {row["class"] for row in rows if row["split"] == split}
        if classes != set(INTENT_CLASSES):
            raise ValueError(f"{split} lacks class coverage: {sorted(classes)}")
    return rows, protocol


def assert_no_leakage(rows: list[dict[str, str]]) -> bool:
    source_splits: dict[str, set[str]] = defaultdict(set)
    signer_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"invalid split for {row['sample_id']}")
        source_splits[row["source_sample_id"]].add(row["split"])
        signer_splits[row["signer_id"]].add(row["split"])
        if row["is_augmented"].lower() == "true" and not row["augmentation_parent"]:
            raise ValueError("augmented sample has no parent")
    leaking = {source: splits for source, splits in source_splits.items() if len(splits) > 1}
    if leaking:
        raise ValueError(f"source/augmentation leakage: {leaking}")
    protocol_is_signer_independent = all(len(splits) == 1 for splits in signer_splits.values())
    if any(row["split"] == "" for row in rows):
        raise ValueError("unassigned split")
    return protocol_is_signer_independent


def load_arrays(rows: list[dict[str, str]], dataset_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result: dict[str, tuple[list[np.ndarray], list[int]]] = {
        split: ([], []) for split in ("train", "val", "test")
    }
    for row in rows:
        path = (dataset_root / row["landmark_path"]).resolve()
        if dataset_root.resolve() not in path.parents:
            raise ValueError(f"sample path escapes dataset root: {row['sample_id']}")
        sequence = np.load(path, allow_pickle=False)
        if sequence.shape != (30, 261) or sequence.dtype.kind not in "fc":
            raise ValueError(f"invalid 30x261 numeric sample: {row['sample_id']}")
        if not np.isfinite(sequence).all():
            raise ValueError(f"non-finite sample: {row['sample_id']}")
        result[row["split"]][0].append(sequence.astype(np.float32))
        result[row["split"]][1].append(INTENT_CLASSES.index(row["class"]))
    return {
        split: (np.stack(values), np.asarray(labels, dtype=np.int64))
        for split, (values, labels) in result.items()
    }


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def manifest_fingerprint(rows: list[dict[str, str]], dataset_root: Path) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["sample_id"]):
        digest.update("|".join(row[field] for field in MANIFEST_FIELDS).encode("utf-8"))
        digest.update((dataset_root / row["landmark_path"]).read_bytes())
    return digest.hexdigest()


def summarize(rows: list[dict[str, str]]) -> dict:
    return {
        "samples_by_class": dict(Counter(row["class"] for row in rows)),
        "samples_by_split": dict(Counter(row["split"] for row in rows)),
        "signers": sorted({row["signer_id"] for row in rows}),
        "source_samples": len({row["source_sample_id"] for row in rows}),
    }
