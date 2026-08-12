"""Neutral collector QA: opens camera, extracts features, and discards everything."""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from data_collector.collector import _sample_indices
from pipeline.landmark_extractor import LandmarkExtractor


def run(args: argparse.Namespace) -> dict:
    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("camera unavailable")
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    extractor = LandmarkExtractor()
    if not extractor.has_solutions:
        camera.release()
        raise SystemExit("MediaPipe Holistic unavailable")

    attempts = 0
    try:
        while True:
            attempts += 1
            for remaining in range(args.countdown, 0, -1):
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("camera frame read failed during countdown")
                if not args.no_preview:
                    cv2.putText(frame, f"NEUTRAL QA: {remaining}", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.imshow("SAMBUT neutral collector QA", frame)
                    cv2.waitKey(1000)
                else:
                    time.sleep(1)

            frames: list[np.ndarray] = []
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if not ok:
                    continue
                frames.append(frame.copy())
                if not args.no_preview:
                    cv2.imshow("SAMBUT neutral collector QA", frame)
                    cv2.waitKey(1)
            indices = _sample_indices(len(frames))
            selected = [cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB) for index in indices]
            features = extractor.extract_sequence(selected).astype(np.float32)
            valid = features.shape == (30, 261) and np.isfinite(features).all()
            if args.auto_accept_and_discard:
                decision = "y"
            else:
                decision = input(
                    "Accept technical QA result and discard? [y]es / [r]ecord again / [q]uit: "
                ).strip().lower()
            if decision == "r":
                continue
            if decision != "y":
                raise SystemExit("neutral collector QA cancelled; nothing saved")
            if not valid:
                raise RuntimeError("feature contract failed")
            return {
                "status": "PASS",
                "camera_opened": True,
                "countdown_seconds": args.countdown,
                "recording_duration_seconds": args.duration,
                "captured_frame_count": len(frames),
                "sampled_frame_count": len(indices),
                "feature_shape": list(features.shape),
                "attempts": attempts,
                "saved_files": 0,
                "linguistic_label": None,
            }
    finally:
        extractor.__exit__(None, None, None)
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Discard-only neutral camera collector QA")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--auto-accept-and-discard", action="store_true")
    args = parser.parse_args()
    if not 2.0 <= args.duration <= 3.0:
        parser.error("duration must be 2.0-3.0 seconds")
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
