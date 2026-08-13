from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import json
import os
import re
import threading
import uuid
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
from detector_service.temporal import aggregate_temporal

MODEL_PATH = Path(os.getenv("SAMBUT_DETECTOR_MODEL", Path(__file__).parents[1] / "artifacts" / "sign-new-v9-yolo11n.pt"))
CONFIDENCE_THRESHOLD = float(os.getenv("SAMBUT_DETECTOR_CONFIDENCE", "0.50"))
MIN_TARGET_FRAMES = int(os.getenv("SAMBUT_DETECTOR_MIN_FRAMES", "6"))
MIN_CONSECUTIVE_FRAMES = int(os.getenv("SAMBUT_DETECTOR_MIN_CONSECUTIVE", "3"))
MIN_WINDOW_SHARE = float(os.getenv("SAMBUT_DETECTOR_MIN_WINDOW_SHARE", "0.20"))
DOMINANT_SHARE = float(os.getenv("SAMBUT_DETECTOR_DOMINANT_SHARE", "0.70"))
DIAGNOSTIC_FLOOR = float(os.getenv("SAMBUT_DETECTOR_DIAGNOSTIC_FLOOR", "0.05"))
DEV_DIAGNOSTICS = os.getenv("SAMBUT_DEV_DIAGNOSTICS", "0") == "1"
REHEARSAL_DIR = Path(os.getenv(
    "SAMBUT_REHEARSAL_DIR",
    Path(os.getenv("LOCALAPPDATA", Path.cwd())) / "SAMBUT Demo" / "rehearsal-runs",
))
CALIBRATION_DIR = Path(os.getenv(
    "SAMBUT_CALIBRATION_DIR",
    Path(os.getenv("LOCALAPPDATA", Path.cwd())) / "SAMBUT Demo" / "calibration-runs",
))
CALIBRATION_UNLOCKED = os.getenv("SAMBUT_CALIBRATION_UNLOCKED", "0") == "1"
MODEL_ID = os.getenv("SAMBUT_DETECTOR_MODEL_ID", "sign-new-v9-yolo11n-local")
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


class CalibrationCaptureRequest(DiagnosticFrameRequest):
    run_id: str = Field(min_length=8, max_length=80)
    intended_class: str = Field(pattern="^(Iya|Tidak|Tolong)$")
    camera_label: str = Field(max_length=200)
    capture_width: int = Field(ge=1, le=7680)
    capture_height: int = Field(ge=1, le=4320)


class CalibrationDecisionRequest(BaseModel):
    run_id: str = Field(min_length=8, max_length=80)
    burst_id: str = Field(min_length=8, max_length=80)
    accepted: bool


def aggregate_votes(frame_votes: list[tuple[str, float] | None]) -> tuple[str, str, float, dict]:
    label, confidence, detail = aggregate_temporal(
        frame_votes,
        minimum_support=MIN_TARGET_FRAMES,
        minimum_consecutive=MIN_CONSECUTIVE_FRAMES,
        minimum_window_share=MIN_WINDOW_SHARE,
        minimum_class_purity=DOMINANT_SHARE,
    )
    if label is None:
        return "UNKNOWN", "SIGN_UNKNOWN", 0.0, detail
    return "MATCHED", TARGETS[label], confidence, detail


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
    return {
        "ready": True,
        "model_id": MODEL_ID,
        "model_sha256": model_sha256,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "temporal_rule": {
            "window_frames": 30,
            "minimum_target_frames": MIN_TARGET_FRAMES,
            "minimum_consecutive_frames": MIN_CONSECUTIVE_FRAMES,
            "minimum_window_share": MIN_WINDOW_SHARE,
            "minimum_class_purity": DOMINANT_SHARE,
        },
    }


@app.post("/predict")
def predict(body: FrameRequest):
    try:
        images = decode_frames(body.frames)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    started = perf_counter()
    results = model.predict(images, imgsz=320, conf=CONFIDENCE_THRESHOLD, device="cpu", verbose=False)
    frame_votes: list[tuple[str, float] | None] = []
    for result in results:
        frame_targets = []
        for class_id, confidence in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = str(model.names[int(class_id)]).strip().casefold()
            if label in TARGETS:
                frame_targets.append((label, float(confidence)))
        distinct = {label for label, _ in frame_targets}
        if len(distinct) == 1:
            frame_votes.append(max(frame_targets, key=lambda item: item[1]))
        else:
            frame_votes.append(None)
    status, intent, confidence, temporal = aggregate_votes(frame_votes)
    return {"status": status, "intent": intent, "confidence": confidence, "latency_ms": round((perf_counter() - started) * 1000), "target_vote_frames": sum(v is not None for v in frame_votes), "temporal": temporal}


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
    frame_votes: list[tuple[str, float] | None] = []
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
            frame_votes.append(max(frame_targets, key=lambda item: item[1]))
        else:
            frame_votes.append(None)
        per_frame.append({
            "index": index,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "detections": frame_detections,
            "top_below_threshold": next((item for item in frame_detections if not item["above_production_threshold"]), None),
        })
    votes = [vote for vote in frame_votes if vote is not None]
    status, intent, confidence, temporal = aggregate_votes(frame_votes)
    counts = Counter(label for label, _ in votes)
    dominant_count = counts.most_common(1)[0][1] if counts else 0
    failure_category = None if status == "MATCHED" else classify_diagnostic(
        per_frame, votes, MIN_TARGET_FRAMES, DOMINANT_SHARE
    )
    if status != "MATCHED" and votes and failure_category == "OTHER":
        failure_category = "TEMPORAL_CONSENSUS_FAIL"
    decision = {
        "status": status,
        "intent": intent,
        "confidence": confidence,
        "target_vote_count": len(votes),
        "dominant_share": round(dominant_count / len(votes), 4) if votes else 0.0,
        "failure_category": failure_category,
        "temporal": temporal,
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


def _require_calibration() -> None:
    if not DEV_DIAGNOSTICS or not CALIBRATION_UNLOCKED:
        raise HTTPException(status_code=404, detail="Calibration is locked")


def _safe_run_path(run_id: str) -> Path:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=422, detail="Invalid calibration run_id")
    return CALIBRATION_DIR / run_id


@app.get("/calibration/status")
def calibration_status():
    return {
        "unlocked": bool(DEV_DIAGNOSTICS and CALIBRATION_UNLOCKED),
        "status": "SINGLE_OPERATOR_CALIBRATION_ONLY",
        "linguistic_validation": False,
        "raw_storage": "local-only",
    }


@app.post("/calibration/capture")
def calibration_capture(body: CalibrationCaptureRequest):
    _require_calibration()
    run_path = _safe_run_path(body.run_id)
    diagnostic = run_diagnostic(body)
    images = decode_frames(body.frames)
    burst_id = "burst-" + uuid.uuid4().hex[:12]
    burst_path = run_path / burst_id
    burst_path.mkdir(parents=True, exist_ok=False)
    frame_rows = []
    for index, (frame, detail) in enumerate(zip(body.frames, diagnostic["per_frame"])):
        payload = base64.b64decode(frame.split(",", 1)[1])
        frame_name = f"frame-{index:02d}.jpg"
        (burst_path / frame_name).write_bytes(payload)
        detections = detail["detections"]
        proposal = max(detections, key=lambda item: item["confidence"], default=None)
        frame_rows.append({"file": frame_name, "proposal": proposal})
    review_item = max(
        ((index, row["proposal"]) for index, row in enumerate(frame_rows) if row["proposal"]),
        key=lambda item: item[1]["confidence"],
        default=None,
    )
    metadata = {
        "schema_version": "sambut-p86-calibration-v1",
        "run_id": body.run_id,
        "burst_id": burst_id,
        "intended_class": body.intended_class,
        "camera_label": body.camera_label,
        "capture_resolution": [body.capture_width, body.capture_height],
        "crop_size": [640, 640],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "review_status": "PENDING",
        "annotation_policy": "highest-confidence existing detector box proposal; human accept/reject",
        "frames": frame_rows,
        "diagnostic_decision": diagnostic["decision"],
    }
    (burst_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"burst_id": burst_id, "proposal_frame_index": review_item[0] if review_item else None, "proposal_box": review_item[1]["box_xyxy"] if review_item else None, "diagnostic": diagnostic["decision"], "raw_frames_retained_locally": True}


@app.post("/calibration/decision")
def calibration_decision(body: CalibrationDecisionRequest):
    _require_calibration()
    if not RUN_ID_PATTERN.fullmatch(body.burst_id):
        raise HTTPException(status_code=422, detail="Invalid burst_id")
    metadata_path = _safe_run_path(body.run_id) / body.burst_id / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Calibration burst not found")
    with _rehearsal_lock:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["review_status"] != "PENDING":
            raise HTTPException(status_code=409, detail="Calibration burst already reviewed")
        metadata["review_status"] = "ACCEPTED" if body.accepted else "REJECTED"
        metadata["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"burst_id": body.burst_id, "review_status": metadata["review_status"]}
