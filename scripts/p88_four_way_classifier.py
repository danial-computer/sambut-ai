"""One-shot P8.8 SIGN_NEW four-way classification experiment.

Preserves the published train/valid/test membership, letterboxes every image,
maps Iya/Tidak/Tolong directly, collapses the 12 remaining source classes to
UNKNOWN, and excludes multi-semantic images. Human calibration bursts are
evaluation-only in this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SOURCE_NAMES = ["Ambil", "Apa-kabar", "Di-mana", "Di-sana", "Di-sini", "Iya", "Jam", "Kamu", "Nama", "Rumah", "Sama", "Saya", "Siapa", "Tidak", "Tolong"]
TARGET_MAP = {5: "Iya", 13: "Tidak", 14: "Tolong"}
CLASSES = ["Iya", "Tidak", "Tolong", "UNKNOWN"]


def letterbox(src: Path, dst: Path, size: int = 224) -> None:
    image = cv2.imread(str(src))
    if image is None:
        raise ValueError(f"unreadable image: {src}")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), canvas):
        raise OSError(f"failed writing {dst}")


def semantic_class(label_path: Path) -> tuple[str | None, list[int]]:
    ids = sorted({int(line.split()[0]) for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()})
    if len(ids) != 1:
        return None, ids
    return TARGET_MAP.get(ids[0], "UNKNOWN"), ids


def build_dataset(source: Path, output: Path) -> dict:
    split_map = {"train": "train", "valid": "val", "test": "test"}
    manifest, excluded = [], []
    counts = {}
    for source_split, cls_split in split_map.items():
        counter = Counter()
        for image_path in sorted((source / source_split / "images").glob("*")):
            label_path = source / source_split / "labels" / f"{image_path.stem}.txt"
            cls, ids = semantic_class(label_path)
            if cls is None:
                excluded.append({"split": source_split, "image": image_path.name, "source_class_ids": ids})
                continue
            dst = output / cls_split / cls / image_path.name
            letterbox(image_path, dst)
            counter[cls] += 1
            manifest.append({"source_split": source_split, "classification_split": cls_split, "image": image_path.name, "class": cls, "source_class": SOURCE_NAMES[ids[0]]})
        counts[cls_split] = dict(counter)
    (output / "conversion-manifest.json").write_text(json.dumps({"counts": counts, "excluded": excluded, "records": manifest}, indent=2), encoding="utf-8")
    return {"counts": counts, "excluded_count": len(excluded), "record_count": len(manifest)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def predict_paths(model: YOLO, paths: list[Path], batch: int = 32) -> tuple[list[str], list[float], float]:
    start = time.perf_counter()
    results = model.predict(source=[str(p) for p in paths], imgsz=224, batch=batch, verbose=False, device="cpu")
    elapsed = time.perf_counter() - start
    labels, confidence = [], []
    for result in results:
        idx = int(result.probs.top1)
        labels.append(result.names[idx])
        confidence.append(float(result.probs.top1conf))
    return labels, confidence, elapsed


def evaluate(model: YOLO, data_dir: Path, physical_root: Path | None, output: Path) -> dict:
    y_true, paths = [], []
    for cls in CLASSES:
        for path in sorted((data_dir / "test" / cls).glob("*")):
            y_true.append(cls)
            paths.append(path)
    y_pred, confidence, elapsed = predict_paths(model, paths)
    cm = [[sum(t == actual and p == predicted for t, p in zip(y_true, y_pred)) for predicted in CLASSES] for actual in CLASSES]
    report = {}
    for i, cls in enumerate(CLASSES):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        report[cls] = {"precision": precision, "recall": recall, "f1-score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "support": support}
    report["macro avg"] = {key: sum(report[c][key] for c in CLASSES) / len(CLASSES) for key in ("precision", "recall", "f1-score")}
    report["macro avg"]["support"] = len(y_true)
    unknown_indices = [i for i, label in enumerate(y_true) if label == "UNKNOWN"]
    false_accepts = sum(y_pred[i] != "UNKNOWN" for i in unknown_indices)
    physical = []
    if physical_root and physical_root.exists():
        for metadata_path in sorted(physical_root.glob("*/*/metadata.json")):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("review_status") != "ACCEPTED" or metadata.get("intended_class") not in {"Iya", "Tidak", "Tolong", "Neutral"}:
                continue
            frame_paths = sorted(metadata_path.parent.glob("frame-*.jpg"))
            if not frame_paths:
                continue
            prepared = output / "physical-letterbox" / metadata["burst_id"]
            prepared_paths = []
            for frame in frame_paths:
                dst = prepared / frame.name
                letterbox(frame, dst)
                prepared_paths.append(dst)
            labels, confs, duration = predict_paths(model, prepared_paths)
            votes = Counter(labels)
            physical.append({"run_id": metadata["run_id"], "burst_id": metadata["burst_id"], "intended_class": metadata["intended_class"], "frames": len(labels), "votes": dict(votes), "dominant": votes.most_common(1)[0][0], "dominant_share": votes.most_common(1)[0][1] / len(labels), "max_confidence": max(confs), "latency_ms_per_frame": duration * 1000 / len(labels)})
    repeated_path = paths[0]
    repeat_labels, repeat_conf, repeat_elapsed = predict_paths(model, [repeated_path] * 20, batch=20)
    result = {
        "public_test": {"support": len(y_true), "classification_report": report, "confusion_matrix_labels": CLASSES, "confusion_matrix": cm, "unknown_support": len(unknown_indices), "unknown_false_accepts": false_accepts, "unknown_false_accept_rate": false_accepts / len(unknown_indices), "latency_ms_per_image": elapsed * 1000 / len(paths)},
        "determinism": {"repeats": 20, "single_label": len(set(repeat_labels)) == 1, "max_confidence_delta": max(repeat_conf) - min(repeat_conf), "latency_ms_per_image": repeat_elapsed * 1000 / 20},
        "saved_physical_bursts": physical,
    }
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-root", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    random.seed(88); np.random.seed(88)
    args.output.mkdir(parents=True, exist_ok=True)
    data_dir = args.output / "dataset"
    conversion = build_dataset(args.source, data_dir)
    model = YOLO("yolo11n-cls.pt")
    train_result = model.train(data=str(data_dir), epochs=args.epochs, patience=3, imgsz=224, batch=32, device="cpu", workers=0, seed=88, deterministic=True, project=str(args.output / "training"), name="yolo11n-cls-four-way", exist_ok=True, pretrained=True, optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005, warmup_epochs=1, hsv_h=0.0, hsv_s=0.1, hsv_v=0.1, degrees=0.0, translate=0.0, scale=0.1, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0, auto_augment=None, erasing=0.0, plots=True, verbose=True)
    best = Path(train_result.save_dir) / "weights" / "best.pt"
    candidate = YOLO(str(best))
    evaluation = evaluate(candidate, data_dir, args.physical_root, args.output)
    summary = {"architecture": "Ultralytics YOLO11n-cls", "seed": 88, "epochs_requested": args.epochs, "preprocessing": "224x224 full-frame aspect-preserving letterbox", "horizontal_flip": False, "human_training_data_used": False, "conversion": conversion, "model_path": str(best), "model_sha256": sha256(best), "evaluation_path": str(args.output / "evaluation.json"), "fitness": float(getattr(train_result, "fitness", 0.0) or 0.0)}
    (args.output / "experiment-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
