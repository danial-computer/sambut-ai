"""Developer-only physical webcam and checked-in detector probe.

Frames are never retained. Metrics are written only when --output is supplied.
Keys during an interactive run: i=Iya, t=Tidak, h=Tolong, n=Neutral,
space=record the current attempt, q=quit.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "sign-new-v9-yolo11n.pt"
TARGETS = {"iya": "SIGN_YES", "tidak": "SIGN_NO", "tolong": "SIGN_HELP"}


def open_camera(index: int):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            ok, frame = camera.read()
            if ok and frame is not None and frame.size:
                return camera, backend, frame
        camera.release()
    return None, None, None


def enumerate_cameras(limit: int = 5):
    found = []
    for index in range(limit):
        camera, backend, frame = open_camera(index)
        if camera is not None:
            found.append({"index": index, "backend": int(backend), "width": int(frame.shape[1]), "height": int(frame.shape[0])})
            camera.release()
    return found


def windows_camera_names():
    try:
        output = subprocess.run(
            ["pnputil", "/enum-devices", "/class", "Camera"],
            capture_output=True, text=True, timeout=15, check=False,
        ).stdout
        names = []
        for line in output.splitlines():
            if "Device Description:" in line:
                names.append(line.split(":", 1)[1].strip())
        return names
    except (OSError, subprocess.SubprocessError):
        return []


def detect(model, frame, threshold: float):
    result = model.predict(frame, imgsz=320, conf=threshold, device="cpu", verbose=False)[0]
    candidates = []
    for class_id, confidence in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        label = str(model.names[int(class_id)]).strip().casefold()
        if label in TARGETS:
            candidates.append((label, float(confidence)))
    if not candidates:
        return "SIGN_UNKNOWN", 0.0
    label, confidence = max(candidates, key=lambda item: item[1])
    return TARGETS[label], confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-index", type=int)
    parser.add_argument("--prefer", default="C270", help="Friendly-name preference for diagnostics; does not assert name-to-index mapping")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    friendly_names = windows_camera_names()
    cameras = enumerate_cameras()
    preferred_names = [name for name in friendly_names if args.prefer.casefold() in name.casefold()]
    report = {"windows_camera_names": friendly_names, "preferred_name_matches": preferred_names, "name_index_mapping_verified": False, "enumerated": cameras, "selected": None, "frames": 0, "detections": {}, "attempts": []}
    if not cameras:
        report["status"] = "OS_HARDWARE_CAMERA_BLOCKER"
        if args.output:
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)
    index = args.camera_index if args.camera_index is not None else cameras[0]["index"]
    camera, backend, frame = open_camera(index)
    if camera is None:
        raise SystemExit(f"Camera index {index} cannot be opened")
    report["selected"] = {"index": index, "backend": int(backend)}
    model = YOLO(str(MODEL))
    active_label = "Neutral"
    started = time.perf_counter()
    counts = Counter()
    last = started
    try:
        while time.perf_counter() - started < args.seconds:
            ok, frame = camera.read()
            if not ok or frame is None:
                report["read_error"] = True
                break
            intent, confidence = detect(model, frame, args.threshold)
            counts[intent] += 1
            report["frames"] += 1
            now = time.perf_counter()
            fps = 1 / max(now - last, 1e-6)
            last = now
            if not args.no_display:
                cv2.putText(frame, f"{intent} {confidence:.2f} | {fps:.1f} FPS | label={active_label}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
                cv2.imshow("SAMBUT developer webcam probe", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                active_label = {ord("i"): "Iya", ord("t"): "Tidak", ord("h"): "Tolong", ord("n"): "Neutral"}.get(key, active_label)
                if key == 32:
                    report["attempts"].append({"label": active_label, "prediction": intent, "confidence": confidence})
    finally:
        camera.release()
        cv2.destroyAllWindows()
    report["detections"] = dict(counts)
    report["status"] = "CAMERA_STREAM_PASS" if report["frames"] else "CAMERA_READ_BLOCKER"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
