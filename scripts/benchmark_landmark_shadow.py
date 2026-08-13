"""Static landmark shadow benchmark; never promotes a production model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

TARGETS = {"Iya", "Tidak", "Tolong"}


def vector(result) -> np.ndarray | None:
    values = []
    pose = result.pose_landmarks.landmark if result.pose_landmarks else []
    for index in (0, 11, 12, 13, 14, 15, 16):
        point = pose[index] if len(pose) > index else None
        values.extend((point.x, point.y, point.z, point.visibility) if point else (0.0, 0.0, 0.0, 0.0))
    hands = []
    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        if hand:
            wrist = hand.landmark[0]
            scale = max(np.hypot(p.x - wrist.x, p.y - wrist.y) for p in hand.landmark) or 1.0
            hands.extend(([(p.x - wrist.x) / scale, (p.y - wrist.y) / scale, (p.z - wrist.z) / scale] for p in hand.landmark))
        else:
            hands.extend([[0.0, 0.0, 0.0]] * 21)
    flat = np.asarray(values + [item for point in hands for item in point], dtype=np.float32)
    return flat if np.any(flat[-126:]) else None


def load_split(root: Path, split: str, holistic) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows, labels, files = [], [], []
    for image_path in sorted((root / split / "images").iterdir()):
        label_path = root / split / "labels" / f"{image_path.stem}.txt"
        class_names = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                class_names.append(["Ambil","Apa-kabar","Di-mana","Di-sana","Di-sini","Iya","Jam","Kamu","Nama","Rumah","Sama","Saya","Siapa","Tidak","Tolong"][int(line.split()[0])])
        label = next((name for name in class_names if name in TARGETS), "NONE")
        image = cv2.imread(str(image_path))
        result = holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        features = vector(result)
        if features is not None:
            rows.append(features); labels.append(label); files.append(image_path.name)
    return np.asarray(rows), np.asarray(labels), files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=0, min_detection_confidence=0.35) as holistic:
        x_train, y_train, train_files = load_split(args.dataset, "train", holistic)
        x_val, y_val, val_files = load_split(args.dataset, "valid", holistic)
        x_test, y_test, test_files = load_split(args.dataset, "test", holistic)
    model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=0.1, random_state=87)
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    labels = ["Iya", "Tidak", "Tolong", "NONE"]
    report = classification_report(y_test, prediction, labels=labels, output_dict=True, zero_division=0)
    bundle = args.output / "landmark-shadow.joblib"; joblib.dump(model, bundle)
    result = {
        "status": "SHADOW_ONLY_STATIC_SOURCE",
        "feature": "normalized MediaPipe Holistic pose subset + bilateral hand landmarks",
        "train_detected": len(y_train), "validation_detected": len(y_val), "test_detected": len(y_test),
        "report": report, "confusion_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=labels).tolist(),
        "model_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "limitations": ["static images cannot establish motion-dependent semantics", "no fresh physical evaluation", "missing hands are excluded"],
    }
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
