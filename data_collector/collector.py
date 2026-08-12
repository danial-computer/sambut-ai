"""Local, consent-gated collection for traceable human R0 samples."""

from __future__ import annotations

import argparse
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from config import INTENT_CLASSES, SEQUENCE_LENGTH
from data_collector.manifest import SampleRecord, append_record, load_sign_definitions
from pipeline.landmark_extractor import LandmarkExtractor


def _safe_id(value: str, field: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,64}", value):
        raise ValueError(f"{field} must use 2-64 letters, digits, underscores, or hyphens")
    return value


def _sample_indices(frame_count: int) -> np.ndarray:
    if frame_count < SEQUENCE_LENGTH:
        raise ValueError(f"recording has only {frame_count} frames; need at least {SEQUENCE_LENGTH}")
    return np.linspace(0, frame_count - 1, SEQUENCE_LENGTH, dtype=int)


def collect(args: argparse.Namespace) -> None:
    if not args.consent_confirmed:
        raise SystemExit("collection refused: --consent-confirmed is required")
    signer_id = _safe_id(args.signer_id, "signer_id")
    consent_reference = _safe_id(args.consent_reference, "consent_reference")
    definitions = load_sign_definitions(
        Path(args.sign_definitions), require_training_ready=True
    )
    definition = definitions.get(args.sign_definition_id)
    if not definition or definition["class"] != args.class_name:
        raise SystemExit("sign definition does not exist or does not match --class")
    if definition["region"] != args.region:
        raise SystemExit("sign definition region does not match --region")

    root = Path(args.output_dir).resolve()
    manifest_path = root / "dataset_manifest.csv"
    landmark_dir = root / "landmarks"
    raw_dir = root / "raw_video"
    landmark_dir.mkdir(parents=True, exist_ok=True)
    if args.retain_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        raise SystemExit("camera unavailable")
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    extractor = LandmarkExtractor()
    if not extractor.has_solutions:
        camera.release()
        raise SystemExit("MediaPipe Holistic unavailable; zero-feature fallback is forbidden")

    try:
        accepted = 0
        while accepted < args.samples:
            for remaining in range(args.countdown, 0, -1):
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("camera frame read failed during countdown")
                cv2.putText(frame, f"{args.class_name}: {remaining}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("SAMBUT controlled collection", frame)
                cv2.waitKey(1000)

            frames_bgr: list[np.ndarray] = []
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if not ok:
                    continue
                frames_bgr.append(frame.copy())
                cv2.putText(frame, "RECORDING", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)
                cv2.imshow("SAMBUT controlled collection", frame)
                cv2.waitKey(1)

            indices = _sample_indices(len(frames_bgr))
            selected_rgb = [cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB) for i in indices]
            landmarks = extractor.extract_sequence(selected_rgb).astype(np.float32)
            if landmarks.shape != (30, 261) or not np.isfinite(landmarks).all():
                print("Rejected automatically: invalid feature contract")
                continue

            decision = input("Accept sample? [y]es / [r]ecord again / [q]uit: ").strip().lower()
            if decision == "q":
                break
            if decision != "y":
                print("Sample rejected; no manifest row written.")
                continue

            sample_id = f"{signer_id}-{args.class_name.lower()}-{uuid.uuid4().hex[:12]}"
            landmark_path = landmark_dir / f"{sample_id}.npy"
            np.save(landmark_path, landmarks, allow_pickle=False)
            raw_path = ""
            if args.retain_raw:
                video_path = raw_dir / f"{sample_id}.mp4"
                height, width = frames_bgr[0].shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         args.fps, (width, height))
                for frame in frames_bgr:
                    writer.write(frame)
                writer.release()
                raw_path = str(video_path.relative_to(root)).replace("\\", "/")

            append_record(manifest_path, SampleRecord(
                sample_id=sample_id,
                source_sample_id=sample_id,
                class_name=args.class_name,
                signer_id=signer_id,
                is_augmented=False,
                augmentation_parent="",
                split="",
                provenance="controlled_consent_human_camera",
                landmark_path=str(landmark_path.relative_to(root)).replace("\\", "/"),
                raw_video_path=raw_path,
                sign_definition_id=definition["id"],
                validation_status=definition["validation_status"],
                consent_reference=consent_reference,
                region=args.region,
                collected_at=datetime.now(timezone.utc).isoformat(),
            ))
            accepted += 1
            print(f"Accepted {accepted}/{args.samples}: {sample_id}")
    finally:
        extractor.__exit__(None, None, None)
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Consent-gated SAMBUT R0 data collection")
    parser.add_argument("--class", dest="class_name", choices=INTENT_CLASSES, required=True)
    parser.add_argument("--signer-id", required=True)
    parser.add_argument("--consent-confirmed", action="store_true")
    parser.add_argument("--consent-reference", required=True)
    parser.add_argument("--sign-definitions", required=True)
    parser.add_argument("--sign-definition-id", required=True)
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
