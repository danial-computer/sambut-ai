"""TEST_ONLY plumbing proof with non-linguistic numeric fixtures.

This command never trains a target classifier. Its bundle is deliberately
rejected by the production loader through ``artifact_purpose=TEST_ONLY``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from api.inference import SignLanguageInference
from config import INTENT_CLASSES
from data_collector.manifest import MANIFEST_FIELDS, read_manifest
from models.lstm_classifier import build_model
from training.dataset import assign_splits, load_arrays, manifest_fingerprint, write_manifest


def _fixture_rows(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for signer_index, signer in enumerate(("fixture01", "fixture02", "fixture03")):
        for class_index, class_name in enumerate(INTENT_CLASSES):
            sample_id = f"test-only-{signer}-{class_name.lower()}"
            relative_path = f"fixture_landmarks/{sample_id}.npy"
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            base = np.linspace(0.0, 1.0, 30 * 261, dtype=np.float32).reshape(30, 261)
            # Numeric offsets exercise scaler/model shapes; they are not gestures.
            np.save(path, base + signer_index * 0.01 + class_index * 0.001, allow_pickle=False)
            rows.append({
                "sample_id": sample_id,
                "source_sample_id": sample_id,
                "class": class_name,
                "signer_id": signer,
                "is_augmented": "false",
                "augmentation_parent": "",
                "split": "",
                "provenance": "test_only_non_linguistic_fixture",
                "landmark_path": relative_path,
                "raw_video_path": "",
                "sign_definition_id": "TEST_ONLY",
                "validation_status": "TEST_ONLY",
                "consent_reference": "NOT_APPLICABLE_TEST_ONLY",
                "region": "NOT_APPLICABLE_TEST_ONLY",
                "collected_at": "2026-08-12T00:00:00+00:00",
            })
    return rows


def run(output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = _fixture_rows(output)
    input_manifest = output / "fixture_input_manifest.csv"
    write_manifest(input_manifest, rows)
    rows = read_manifest(input_manifest, test_only=True)
    rows, protocol = assign_splits(rows, test_only=True)
    write_manifest(output / "dataset_manifest.csv", rows)
    write_manifest(output / "split_manifest.csv", rows)
    arrays = load_arrays(rows, output)

    x_train, _ = arrays["train"]
    scaler = StandardScaler().fit(x_train.reshape(-1, x_train.shape[-1]))
    joblib.dump(scaler, output / "scaler.joblib")

    model = build_model((30, 261), len(INTENT_CLASSES))
    model_path = output / "best_model.keras"
    model.save(model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    evaluation = {
        "artifact_purpose": "TEST_ONLY",
        "metrics": None,
        "note": "Non-linguistic plumbing fixture; not training or proposal evidence.",
        "split_protocol": protocol,
    }
    (output / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2, sort_keys=True), encoding="utf-8"
    )
    figure, axis = plt.subplots(figsize=(6, 3))
    axis.axis("off")
    axis.text(0.5, 0.5, "TEST_ONLY\nNO CONFUSION MATRIX METRIC", ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=120)
    plt.close(figure)

    metadata = {
        "artifact_purpose": "TEST_ONLY",
        "model_version": "test-only-plumbing-v1",
        "model_sha256": model_sha,
        "class_map": INTENT_CLASSES,
        "feature_spec": "mediapipe-holistic-261-v1",
        "confidence_threshold": 0.5,
        "input_shape": [30, 261],
        "scaler": "scaler.joblib",
        "training_data_fingerprint": manifest_fingerprint(rows, output),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": protocol,
        "regional_variant": "NOT_APPLICABLE_TEST_ONLY",
        "validation_evidence_reference": "NOT_APPLICABLE_TEST_ONLY",
        "evaluation": "evaluation.json",
        "confusion_matrix": "confusion_matrix.png",
        "dataset_manifest": "dataset_manifest.csv",
        "split_manifest": "split_manifest.csv",
    }
    (output / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    adapter = SignLanguageInference(str(model_path))
    if adapter.is_ready() or "TEST_ONLY" not in str(adapter.load_error):
        raise RuntimeError("production loader did not reject TEST_ONLY bundle")
    result = {
        "status": "PASS",
        "artifact_purpose": "TEST_ONLY",
        "production_loader_rejected": True,
        "production_loader_reason": adapter.load_error,
        "manifest_fields": MANIFEST_FIELDS,
    }
    (output / "dry_run_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run non-linguistic TEST_ONLY bundle plumbing")
    parser.add_argument("--output-dir", required=True)
    result = run(Path(parser.parse_args().output_dir))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
