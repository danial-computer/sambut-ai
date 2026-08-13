from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import json
import os
import re
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ultralytics import YOLO
from detector_service.diagnostics import classify_diagnostic

MODEL_PATH = Path(os.getenv("SAMBUT_DETECTOR_MODEL", Path(__file__).parents[1] / "artifacts" / "sign-new-v9-yolo11n.pt"))
CONFIDENCE_THRESHOLD = float(os.getenv("SAMBUT_DETECTOR_CONFIDENCE", "0.50"))
MIN_TARGET_FRAMES = int(os.getenv("SAMBUT_DETECTOR_MIN_FRAMES", "3"))
DOMINANT_SHARE = float(os.getenv("SAMBUT_DETECTOR_DOMINANT_SHARE", "0.70"))
DIAGNOSTIC_FLOOR = float(os.getenv("SAMBUT_DETECTOR_DIAGNOSTIC_FLOOR", "0.05"))
DEV_DIAGNOSTICS = os.getenv("SAMBUT_DEV_DIAGNOSTICS", "0") == "1"
REHEARSAL_DIR = Path(os.getenv(
    "SAMBUT_REHEARSAL_DIR",
    Path(os.getenv("LOCALAPPDATA", Path.cwd())) / "SAMBUT Demo" / "rehearsal-runs",
))
MODEL_ID = "sign-new-v9-yolo11n-local"
TARGETS = {"iya": "SIGN_YES", "tidak": "SIGN_NO", "tolong": "SIGN_HELP"}
REHEARSAL_CLASSES = {"Iya", "Tidak", "Tolong", "Neutral"}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
REHEARSAL_COLUMNS = [
    "attempt_id", "intended_class", "timestamp", "camera_label",
    "capture_resolution", "crop_size", "prediction", "failure_category",
    "target_vote_count", "dominant_share", "final_confidence", "latency_ms",
    "attempt_kind", "run_id",
]
_rehearsal_lock = threading.Lock()


class FrameRequest(BaseModel):
    frames: list[str] = Field(min_length=30, max_length=30)


class DiagnosticFrameRequest(FrameRequest):
    jpeg_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    detector_imgsz: int = Field(default=320, ge=256, le=1280)


class RehearsalAttemptRequest(DiagnosticFrameRequest):
    run_id: str = Field(min_length=8, max_length=80)
    attempt_id: int = Field(ge=1)
    intended_class: str
    camera_label: str = Field(max_length=200)
    capture_width: int = Field(ge=1, le=7680)
    capture_height: int = Field(ge=1, le=4320)
    crop_size: int = Field(default=640, ge=1, le=2048)
    attempt_kind: str = Field(default="PRIMARY", pattern="^(PRIMARY|RETRY)$")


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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["content-type"],
)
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


@app.post("/diagnose")
def diagnose(body: DiagnosticFrameRequest):
    if not DEV_DIAGNOSTICS:
        raise HTTPException(status_code=404, detail="Dev diagnostics are disabled")
    return run_diagnostic(body)


def run_diagnostic(body: DiagnosticFrameRequest) -> dict:
    try:
        images = decode_frames(body.frames)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    started = perf_counter()
    results = model.predict(images, imgsz=body.detector_imgsz, conf=DIAGNOSTIC_FLOOR, device="cpu", verbose=False)
    per_frame: list[dict] = []
    votes: list[tuple[str, float]] = []
    for index, (image, result) in enumerate(zip(images, results)):
        frame_detections = []
        frame_targets = []
        for class_id, confidence, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
            label = str(model.names[int(class_id)]).strip()
            folded = label.casefold()
            detection = {
                "label": label,
                "confidence": round(float(confidence), 6),
                "target": folded in TARGETS,
                "above_production_threshold": float(confidence) >= CONFIDENCE_THRESHOLD,
                "box_xyxy": [round(float(value), 2) for value in box],
            }
            frame_detections.append(detection)
            if folded in TARGETS and float(confidence) >= CONFIDENCE_THRESHOLD:
                frame_targets.append((folded, float(confidence)))
        distinct = {label for label, _ in frame_targets}
        if len(distinct) == 1:
            votes.append(max(frame_targets, key=lambda item: item[1]))
        per_frame.append({
            "index": index,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "detections": frame_detections,
            "top_below_threshold": next((item for item in frame_detections if not item["above_production_threshold"]), None),
        })
    status, intent, confidence = aggregate_votes(votes)
    counts = Counter(label for label, _ in votes)
    dominant_count = counts.most_common(1)[0][1] if counts else 0
    decision = {
        "status": status,
        "intent": intent,
        "confidence": confidence,
        "target_vote_count": len(votes),
        "dominant_share": round(dominant_count / len(votes), 4) if votes else 0.0,
        "failure_category": None if status == "MATCHED" else classify_diagnostic(per_frame, votes, MIN_TARGET_FRAMES, DOMINANT_SHARE),
    }
    dimensions = sorted({f"{frame['width']}x{frame['height']}" for frame in per_frame})
    return {
        "diagnostic_only": True,
        "frames_retained": False,
        "frame_count": len(per_frame),
        "original_dimensions": dimensions,
        "reported_jpeg_quality": body.jpeg_quality,
        "detector_imgsz": body.detector_imgsz,
        "diagnostic_floor": DIAGNOSTIC_FLOOR,
        "production_threshold": CONFIDENCE_THRESHOLD,
        "per_frame": per_frame,
        "decision": decision,
        "latency_ms": round((perf_counter() - started) * 1000),
    }


def _validate_rehearsal_attempt(body: RehearsalAttemptRequest) -> None:
    if not RUN_ID_PATTERN.fullmatch(body.run_id):
        raise HTTPException(status_code=422, detail="Invalid rehearsal run_id")
    if body.intended_class not in REHEARSAL_CLASSES:
        raise HTTPException(status_code=422, detail="Invalid intended_class")


def _record_rehearsal(body: RehearsalAttemptRequest, diagnostic: dict) -> dict:
    decision = diagnostic["decision"]
    timestamp = datetime.now(timezone.utc).isoformat()
    row = {
        "attempt_id": body.attempt_id,
        "intended_class": body.intended_class,
        "timestamp": timestamp,
        "camera_label": body.camera_label,
        "capture_resolution": f"{body.capture_width}x{body.capture_height}",
        "crop_size": f"{body.crop_size}x{body.crop_size}",
        "prediction": decision["intent"] if decision["status"] == "MATCHED" else "SIGN_UNKNOWN",
        "failure_category": decision["failure_category"] or "NONE",
        "target_vote_count": decision["target_vote_count"],
        "dominant_share": decision["dominant_share"],
        "final_confidence": round(float(decision["confidence"]), 6),
        "latency_ms": diagnostic["latency_ms"],
        "attempt_kind": body.attempt_kind,
        "run_id": body.run_id,
    }
    detail = {
        "schema_version": "sambut-p86-rehearsal-v1",
        "frames_retained": False,
        "row": row,
        "diagnostic": diagnostic,
    }
    with _rehearsal_lock:
        REHEARSAL_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = REHEARSAL_DIR / f"{body.run_id}.csv"
        jsonl_path = REHEARSAL_DIR / f"{body.run_id}.jsonl"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=REHEARSAL_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(detail, ensure_ascii=False, separators=(",", ":")) + "\n")
    return row


@app.post("/rehearsal/attempt")
def rehearsal_attempt(body: RehearsalAttemptRequest):
    if not DEV_DIAGNOSTICS:
        raise HTTPException(status_code=404, detail="Dev diagnostics are disabled")
    _validate_rehearsal_attempt(body)
    diagnostic = run_diagnostic(body)
    row = _record_rehearsal(body, diagnostic)
    return {"persisted": True, "frames_retained": False, "row": row, **diagnostic}
