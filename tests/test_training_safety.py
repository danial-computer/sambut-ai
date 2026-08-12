from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from config import INTENT_CLASSES
from data_collector.augment import assert_parent_split, augment_after_split
from data_collector.manifest import MANIFEST_FIELDS, load_sign_definitions, validate_rows
from training.dataset import assign_splits, assert_no_leakage, load_arrays
from training.run_pipeline import _select_threshold


ROOT = Path(__file__).resolve().parents[1]


def _record(class_name: str, signer: str, index: int) -> dict[str, str]:
    sample = f"{signer}-{class_name}-{index}"
    return {
        "sample_id": sample,
        "source_sample_id": sample,
        "class": class_name,
        "signer_id": signer,
        "is_augmented": "false",
        "augmentation_parent": "",
        "split": "",
        "provenance": "controlled_consent_human_camera",
        "landmark_path": f"landmarks/{sample}.npy",
        "raw_video_path": f"raw_video/{sample}.mp4",
        "sign_definition_id": f"definition-{class_name}",
        "validation_status": "UNVALIDATED_R0_SIGN_RESPONSE_VOCABULARY",
        "consent_reference": f"consent-{signer}",
        "collected_at": "2026-08-12T00:00:00+00:00",
    }


def test_active_training_tree_has_no_synthetic_sign_generator() -> None:
    active_roots = ["api", "data_collector", "models", "pipeline", "scripts", "training"]
    forbidden = ("generate_base_kinematic_samples", "VIDEO_SOURCES")
    hits = []
    for relative in active_roots:
        for path in (ROOT / relative).rglob("*.py"):
            content = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in content:
                    hits.append(f"{path.relative_to(ROOT)}:{token}")
    assert hits == []
    quarantine = (ROOT / "legacy" / "unsafe_experiments" / "README.md").read_text(encoding="utf-8")
    assert "NOT FOR PRODUCTION" in quarantine
    assert "not valid SAMBUT evidence" in quarantine


def test_manifest_rejects_synthetic_provenance() -> None:
    row = _record("SIGN_YES", "signer01", 0)
    row["provenance"] = "synthetic kinematic pseudo_sign"
    with pytest.raises(ValueError, match="forbidden synthetic provenance"):
        validate_rows([row])


def test_signer_independent_split_has_no_source_or_signer_leakage() -> None:
    rows = [
        _record(class_name, signer, index)
        for index, signer in enumerate(("signer01", "signer02", "signer03"))
        for class_name in INTENT_CLASSES
    ]
    assigned, protocol = assign_splits(rows)
    assert protocol.startswith("signer-independent")
    assert assert_no_leakage(assigned) is True
    for signer in {row["signer_id"] for row in assigned}:
        assert len({row["split"] for row in assigned if row["signer_id"] == signer}) == 1


def test_augmentation_is_deterministic_and_cannot_cross_split() -> None:
    sequence = np.ones((30, 261), dtype=np.float32)
    first, operation = augment_after_split(sequence, "source-1", 0)
    second, _ = augment_after_split(sequence, "source-1", 0)
    assert np.array_equal(first, second)
    assert "mirror" not in operation
    assert_parent_split("train", "train")
    with pytest.raises(ValueError, match="must remain"):
        assert_parent_split("train", "test")


def test_training_rejects_noncanonical_feature_shape(tmp_path: Path) -> None:
    rows = [
        _record(class_name, signer, index)
        for index, signer in enumerate(("signer01", "signer02", "signer03"))
        for class_name in INTENT_CLASSES
    ]
    assigned, _ = assign_splits(rows)
    for row in assigned:
        path = tmp_path / row["landmark_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.zeros((29, 261), dtype=np.float32), allow_pickle=False)
    with pytest.raises(ValueError, match="invalid 30x261"):
        load_arrays(assigned, tmp_path)


def test_sign_definition_template_cannot_be_used_as_evidence(tmp_path: Path) -> None:
    path = tmp_path / "definitions.json"
    path.write_text(json.dumps({"definitions": [{
        "id": "r0-yes-v1",
        "class": "SIGN_YES",
        "reference": "EVIDENCE_REQUIRED",
        "validator": "team-unqualified",
        "regional_note": "Banten",
        "validation_status": "UNVALIDATED_R0_SIGN_RESPONSE_VOCABULARY",
        "consent_reference": "consent-1",
        "date": "2026-08-12",
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unresolved reference"):
        load_sign_definitions(path)


def test_ood_threshold_prioritizes_false_accept_reduction() -> None:
    target = np.array([[0.90, 0.05, 0.05], [0.80, 0.10, 0.10]])
    ood = np.array([[0.70, 0.20, 0.10], [0.60, 0.25, 0.15]])
    threshold, report = _select_threshold(target, ood)
    assert threshold > 0.70
    assert report["ood_false_accepts"] == 0
    assert report["validation_target_rejections"] == 0


def test_source_grouped_fallback_keeps_parent_groups_together() -> None:
    rows = [
        _record(class_name, "single-signer", index)
        for class_name in INTENT_CLASSES
        for index in range(4)
    ]
    assigned, protocol = assign_splits(rows)
    assert protocol.startswith("source-grouped")
    assert_no_leakage(assigned)
    for source in {row["source_sample_id"] for row in assigned}:
        assert len({row["split"] for row in assigned if row["source_sample_id"] == source}) == 1
