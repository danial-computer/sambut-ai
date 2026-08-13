from __future__ import annotations

import base64
import binascii
import hashlib
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ultralytics import YOLO

MODEL_PATH = Path(os.getenv("SAMBUT_DETECTOR_MODEL", Path(__file__).parents[1] / "artifacts" / "sign-new-v9-yolo11n.pt"))
CONFIDENCE_THRESHOLD = float(os.getenv("SAMBUT_DETECTOR_CONFIDENCE", "0.50"))
MIN_TARGET_FRAMES = int(os.getenv("SAMBUT_DETECTOR_MIN_FRAMES", "3"))
DOMINANT_SHARE = float(os.getenv("SAMBUT_DETECTOR_DOMINANT_SHARE", "0.70"))
MODEL_ID = "sign-new-v9-yolo11n-local"
TARGETS = {"iya": "SIGN_YES", "tidak": "SIGN_NO", "tolong": "SIGN_HELP"}


class FrameRequest(BaseModel):
    frames: list[str] = Field(min_length=30, max_length=30)


def aggregate_votes(votes: list[tuple[str, float]]) -> tuple[str, str, float]:
    if len(votes) < MIN_TARGET_FRAMES:
        return "UNKNOWN", "SIGN_UNKNOWN", 0.0
    counts = Counter(label for label, _ in votes)
    label, count = counts.most_common(1)[0]
    if count / len(votes) < DOMINANT_SHARE:
        return "UNKNOWN", "SIGN_UNKNOWN", 0.0
    confidence = sum(value for name, value in votes if name == label) / count
    return "MATCHED", TARGETS[label], confidence


def decode_frames(frames: list[str]) -> list[np.ndarray]:
    decoded = []
    for frame in frames:
        if not frame.startswith("data:image/jpeg;base64,"):
            raise ValueError("Frames must be JPEG data URLs")
        try:
            payload = base64.b64decode(frame.split(",", 1)[1], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Frame is not valid base64") from exc
        if not payload or len(payload) > 500_000:
            raise ValueError("Frame size is invalid")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Frame is not a valid JPEG image")
        decoded.append(image)
    return decoded


app = FastAPI(title="SAMBUT isolated frame detector", version="1.0.0")
model = YOLO(str(MODEL_PATH))
model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()


@app.get("/health")
def health():
    return {"ready": True, "model_id": MODEL_ID, "model_sha256": model_sha256, "confidence_threshold": CONFIDENCE_THRESHOLD, "minimum_target_frames": MIN_TARGET_FRAMES, "dominant_share": DOMINANT_SHARE}


@app.post("/predict")
def predict(body: FrameRequest):
    try:
        images = decode_frames(body.frames)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    started = perf_counter()
    results = model.predict(images, imgsz=320, conf=CONFIDENCE_THRESHOLD, device="cpu", verbose=False)
    votes: list[tuple[str, float]] = []
    for result in results:
        frame_targets = []
        for class_id, confidence in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = str(model.names[int(class_id)]).strip().casefold()
            if label in TARGETS:
                frame_targets.append((label, float(confidence)))
        distinct = {label for label, _ in frame_targets}
        if len(distinct) == 1:
            votes.append(max(frame_targets, key=lambda item: item[1]))
    status, intent, confidence = aggregate_votes(votes)
    return {"status": status, "intent": intent, "confidence": confidence, "latency_ms": round((perf_counter() - started) * 1000), "target_vote_frames": len(votes)}
