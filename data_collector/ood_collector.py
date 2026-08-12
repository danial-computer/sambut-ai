"""Collect real non-target inputs for UNKNOWN/OOD threshold calibration."""

from __future__ import annotations

import argparse
import csv
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from config import SEQUENCE_LENGTH
from pipeline.landmark_extractor import LandmarkExtractor
from training.run_pipeline import OOD_FIELDS, REQUIRED_OOD_TYPES


OOD_TYPES = sorted(REQUIRED_OOD_TYPES | {"licensed_non_r0_gesture", "framing_failure"})


def _safe(value: str, field: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,64}", value):
        raise ValueError(f"{field} must use 2-64 letters, digits, underscores, or hyphens")
    return value


def collect(args: argparse.Namespace) -> None:
    if not args.consent_confirmed:
        raise SystemExit("OOD collection refused: --consent-confirmed is required")
    signer = _safe(args.signer_id, "signer_id")
    consent = _safe(args.consent_reference, "consent_reference")
    root = Path(args.output_dir).resolve()
    landmark_dir = root / "ood_landmarks"
    raw_dir = root / "ood_raw_video"
    landmark_dir.mkdir(parents=True, exist_ok=True)
    if args.retain_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "ood_manifest.csv"

    camera = cv2.VideoCapture(args.camera_index)
    extractor = LandmarkExtractor()
    if not camera.isOpened() or not extractor.has_solutions:
        camera.release()
        raise SystemExit("camera or MediaPipe Holistic unavailable")
    try:
        accepted = 0
        while accepted < args.samples:
            for remaining in range(args.countdown, 0, -1):
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("camera read failed")
                cv2.putText(frame, f"OOD {args.ood_type}: {remaining}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("SAMBUT OOD collection", frame)
                cv2.waitKey(1000)
            frames: list[np.ndarray] = []
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if ok:
                    frames.append(frame.copy())
                    cv2.imshow("SAMBUT OOD collection", frame)
                    cv2.waitKey(1)
            if len(frames) < SEQUENCE_LENGTH:
                print("Rejected automatically: too few frames")
                continue
            indices = np.linspace(0, len(frames) - 1, SEQUENCE_LENGTH, dtype=int)
            rgb = [cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB) for index in indices]
            features = extractor.extract_sequence(rgb).astype(np.float32)
            if features.shape != (30, 261) or not np.isfinite(features).all():
                print("Rejected automatically: invalid feature contract")
                continue
            decision = input("Accept OOD sample? [y]es / [r]ecord again / [q]uit: ").strip().lower()
            if decision == "q":
                break
            if decision != "y":
                continue

            sample_id = f"{signer}-ood-{args.ood_type}-{uuid.uuid4().hex[:12]}"
            feature_path = landmark_dir / f"{sample_id}.npy"
            np.save(feature_path, features, allow_pickle=False)
            raw_path = ""
            if args.retain_raw:
                video_path = raw_dir / f"{sample_id}.mp4"
                height, width = frames[0].shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         args.fps, (width, height))
                for frame in frames:
                    writer.write(frame)
                writer.release()
                raw_path = str(video_path.relative_to(root)).replace("\\", "/")
            row = {
                "sample_id": sample_id,
                "source_sample_id": sample_id,
                "signer_id": signer,
                "ood_type": args.ood_type,
                "landmark_path": str(feature_path.relative_to(root)).replace("\\", "/"),
                "provenance": "controlled_consent_human_camera",
                "consent_reference": consent,
                "region": args.region,
                "raw_video_path": raw_path,
                "collected_at": datetime.now(timezone.utc).isoformat(),
            }
            exists = manifest.exists()
            with manifest.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=OOD_FIELDS)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
            accepted += 1
            print(f"Accepted {accepted}/{args.samples}: {sample_id}; raw={raw_path or 'not retained'}")
    finally:
        extractor.__exit__(None, None, None)
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Consent-gated SAMBUT OOD collection")
    parser.add_argument("--ood-type", choices=OOD_TYPES, required=True)
    parser.add_argument("--signer-id", required=True)
    parser.add_argument("--consent-confirmed", action="store_true")
    parser.add_argument("--consent-reference", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--retain-raw", action="store_true")
    args = parser.parse_args()
    if args.samples < 1 or not 2.0 <= args.duration <= 3.0:
        parser.error("samples must be positive and duration must be 2.0-3.0 seconds")
    collect(args)


if __name__ == "__main__":
    main()
