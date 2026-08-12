"""Canonical prepare -> train -> evaluate -> calibrate -> package pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from config import INTENT_CLASSES
from data_collector.manifest import (
    FORBIDDEN_PROVENANCE_TERMS,
    load_sign_definitions,
    read_manifest,
)
from training.dataset import (
    assign_splits,
    load_arrays,
    manifest_fingerprint,
    summarize,
    write_manifest,
)


OOD_FIELDS = [
    "sample_id", "source_sample_id", "signer_id", "ood_type",
    "landmark_path", "provenance", "consent_reference", "region",
    "raw_video_path", "collected_at",
]
REQUIRED_OOD_TYPES = {"neutral_no_sign", "incomplete_motion", "ordinary_hand_movement"}


def _load_ood(path: Path, root: Path, target_region: str) -> tuple[np.ndarray, list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != OOD_FIELDS:
            raise ValueError(f"OOD manifest fields must exactly equal {OOD_FIELDS}")
        rows = list(reader)
    if not rows:
        raise ValueError("OOD manifest contains no samples")
    observed_types = {row["ood_type"] for row in rows}
    missing = REQUIRED_OOD_TYPES - observed_types
    if missing:
        raise ValueError(f"OOD manifest lacks required input types: {sorted(missing)}")
    arrays: list[np.ndarray] = []
    for row in rows:
        provenance = row["provenance"].lower()
        if any(term in provenance for term in FORBIDDEN_PROVENANCE_TERMS):
            raise ValueError(f"synthetic OOD provenance forbidden: {row['sample_id']}")
        if not row["signer_id"] or not row["consent_reference"]:
            raise ValueError(f"OOD sample lacks signer/consent trace: {row['sample_id']}")
        if row["region"] != target_region:
            raise ValueError(f"OOD sample region mismatch: {row['sample_id']}")
        sample_path = (root / row["landmark_path"]).resolve()
        if root.resolve() not in sample_path.parents:
            raise ValueError(f"OOD path escapes dataset root: {row['sample_id']}")
        sample = np.load(sample_path, allow_pickle=False)
        if sample.shape != (30, 261) or not np.isfinite(sample).all():
            raise ValueError(f"invalid OOD feature contract: {row['sample_id']}")
        arrays.append(sample.astype(np.float32))
    return np.stack(arrays), rows


def _scale(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    count, timesteps, dimensions = values.shape
    return scaler.transform(values.reshape(-1, dimensions)).reshape(count, timesteps, dimensions)


def _select_threshold(target_probabilities: np.ndarray,
                      ood_probabilities: np.ndarray) -> tuple[float, dict]:
    target_confidence = target_probabilities.max(axis=1)
    ood_confidence = ood_probabilities.max(axis=1)
    candidates = [step / 100 for step in range(34, 100)]
    scored = []
    for candidate in candidates:
        ood_false_accepts = int(np.sum(ood_confidence >= candidate))
        target_rejections = int(np.sum(target_confidence < candidate))
        scored.append((ood_false_accepts, target_rejections, float(candidate)))
    best = min(scored, key=lambda item: (item[0], item[1], item[2]))
    threshold = best[2]
    return threshold, {
        "method": "grid 0.34-0.99; minimize OOD false accepts, then validation target rejections",
        "validation_target_count": int(len(target_confidence)),
        "validation_target_rejections": best[1],
        "ood_count": int(len(ood_confidence)),
        "ood_false_accepts": best[0],
        "target_confidence": target_confidence.tolist(),
        "ood_confidence": ood_confidence.tolist(),
    }


def _save_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = INTENT_CLASSES + ["SIGN_UNKNOWN"]
    figure, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axis.set_yticks(range(len(INTENT_CLASSES)), INTENT_CLASSES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    import keras
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam

    from models.lstm_classifier import build_model

    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()

    dataset_root = Path(args.dataset_root).resolve()
    manifest_path = Path(args.manifest).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    definitions_path = Path(args.sign_definitions).resolve()
    definitions = load_sign_definitions(definitions_path, require_training_ready=True)
    if {definition["class"] for definition in definitions.values()} != set(INTENT_CLASSES):
        raise ValueError("validated sign definitions must cover all three R0 classes")
    if {definition["region"] for definition in definitions.values()} != {args.target_region}:
        raise ValueError("all sign definitions must match --target-region")
    for row in rows:
        definition = definitions.get(row["sign_definition_id"])
        if not definition:
            raise ValueError(f"unknown sign definition: {row['sample_id']}")
        if (definition["class"] != row["class"]
                or definition["validation_status"] != row["validation_status"]):
            raise ValueError(f"sign definition mismatch: {row['sample_id']}")
        if row["region"] != args.target_region or definition["region"] != row["region"]:
            raise ValueError(f"regional definition mismatch: {row['sample_id']}")
    if any(row["is_augmented"].lower() == "true" for row in rows):
        raise ValueError("canonical baseline requires original samples; augment only train after split")
    rows, split_protocol = assign_splits(rows)
    dataset_manifest = output / "dataset_manifest.csv"
    write_manifest(dataset_manifest, rows)
    split_manifest = output / "split_manifest.csv"
    write_manifest(split_manifest, rows)
    arrays = load_arrays(rows, dataset_root)
    ood_raw, ood_rows = _load_ood(
        Path(args.ood_manifest).resolve(), dataset_root, args.target_region
    )
    x_train, y_train = arrays["train"]
    x_val, y_val = arrays["val"]
    x_test, y_test = arrays["test"]

    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
    x_train = _scale(scaler, x_train).astype(np.float32)
    x_val = _scale(scaler, x_val).astype(np.float32)
    x_test = _scale(scaler, x_test).astype(np.float32)
    x_ood = _scale(scaler, ood_raw).astype(np.float32)
    scaler_path = output / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    model = build_model((30, 261), len(INTENT_CLASSES))
    model.compile(optimizer=Adam(learning_rate=args.learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    checkpoint = output / "best_model.keras"
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=args.patience,
                          restore_best_weights=True, verbose=1),
            ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, verbose=1),
        ],
        verbose=2,
        shuffle=True,
    )
    model = keras.models.load_model(checkpoint)

    val_prob = np.asarray(model.predict(x_val, verbose=0))
    ood_prob = np.asarray(model.predict(x_ood, verbose=0))
    threshold, threshold_report = _select_threshold(val_prob, ood_prob)

    started = time.perf_counter()
    test_prob = np.asarray(model.predict(x_test, verbose=0))
    model_latency_ms = (time.perf_counter() - started) * 1000 / len(x_test)
    test_class = np.argmax(test_prob, axis=1)
    test_conf = np.max(test_prob, axis=1)
    rejected = test_conf < threshold
    thresholded = test_class.copy()
    thresholded[rejected] = -1
    report = classification_report(
        y_test,
        thresholded,
        labels=[0, 1, 2],
        target_names=INTENT_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, thresholded, labels=[0, 1, 2, -1])
    _save_confusion_matrix(matrix, output / "confusion_matrix.png")

    deterministic_runs = [np.asarray(model.predict(x_test[:1], verbose=0)) for _ in range(20)]
    max_determinism_delta = float(max(
        np.max(np.abs(deterministic_runs[0] - candidate))
        for candidate in deterministic_runs[1:]
    ))
    fingerprint = manifest_fingerprint(rows, dataset_root)
    model_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    validation_sha = hashlib.sha256(definitions_path.read_bytes()).hexdigest()
    validation_reference = (
        f"sha256:{validation_sha}#" + ",".join(sorted(definitions))
    )
    evaluation = {
        "class_map": INTENT_CLASSES,
        "dataset": summarize(rows),
        "split_protocol": split_protocol,
        "signer_independent": split_protocol.startswith("signer-independent"),
        "classification_report": report,
        "macro_f1": float(f1_score(y_test, thresholded, labels=[0, 1, 2],
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_test, thresholded)),
        "target_rejections": int(np.sum(rejected)),
        "confusion_matrix_labels": INTENT_CLASSES + ["SIGN_UNKNOWN"],
        "confusion_matrix": matrix.tolist(),
        "threshold": threshold,
        "threshold_report": threshold_report,
        "ood_types": sorted({row["ood_type"] for row in ood_rows}),
        "model_size_bytes": checkpoint.stat().st_size,
        "model_only_latency_ms_per_sample": model_latency_ms,
        "determinism_runs": 20,
        "determinism_max_abs_delta": max_determinism_delta,
        "training_history": {key: [float(value) for value in values]
                             for key, values in history.history.items()},
        "seed": args.seed,
    }
    (output / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2, sort_keys=True), encoding="utf-8"
    )
    metadata = {
        "artifact_purpose": "PRODUCTION",
        "model_version": args.model_version,
        "model_sha256": model_sha,
        "class_map": INTENT_CLASSES,
        "feature_spec": "mediapipe-holistic-261-v1",
        "confidence_threshold": threshold,
        "input_shape": [30, 261],
        "scaler": "scaler.joblib",
        "training_data_fingerprint": fingerprint,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": split_protocol,
        "regional_variant": args.target_region,
        "validation_evidence_reference": validation_reference,
        "evaluation": "evaluation.json",
        "confusion_matrix": "confusion_matrix.png",
        "dataset_manifest": "dataset_manifest.csv",
        "split_manifest": "split_manifest.csv",
    }
    (output / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"bundle": str(output), "model_sha256": model_sha,
                      "macro_f1": evaluation["macro_f1"], "threshold": threshold}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonical SAMBUT R0 prepare/train/evaluate/package command"
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sign-definitions", required=True)
    parser.add_argument("--ood-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--target-region", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
