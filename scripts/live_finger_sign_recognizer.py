"""Live interactive webcam hand & finger tracker with BISINDO sign classification.

Inspired by computer vision scripts in D:/computer vision (MediaPipe Tasks HandLandmarker,
finger posture geometry, coordinate smoothing, and YOLO sign detection).

Controls:
  'q' - Quit
  'd' - Toggle landmark / skeleton debug display
  'c' - Clear / reset temporal prediction history
  's' - Save snapshot image
"""
from __future__ import annotations

import argparse
import math
import os
import time
from collections import Counter, deque
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts" / "sign-new-v9-yolo11n.pt"
DEFAULT_TASK = ROOT / "artifacts" / "hand_landmarker.task"

# BISINDO Class Mapping
TARGETS = {
    "iya": "SIGN_YES (Ya)",
    "tidak": "SIGN_NO (Tidak)",
    "tolong": "SIGN_HELP (Tolong / Bantuan)",
}

# 21 Hand Skeleton Connections (MediaPipe standard)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                 # Palm base
]

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [2, 6, 10, 14, 18]


class LiveHandTracker:
    def __init__(self, task_path: Path):
        self.task_path = task_path
        self.detector = None
        self.history_points: dict[int, list[tuple[float, float]]] = {}
        self._init_detector()

    def _init_detector(self):
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            if self.task_path.is_file():
                base_options = python.BaseOptions(model_asset_path=str(self.task_path))
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.4,
                    min_tracking_confidence=0.4,
                )
                self.detector = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            print(f"[HandTracker] MediaPipe Tasks notice: {e}")
            self.detector = None

    def process_frame(self, rgb_frame: np.ndarray):
        if self.detector is None:
            return None
        import mediapipe as mp
        contiguous = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)
        try:
            return self.detector.detect(mp_image)
        except Exception:
            return None

    def get_finger_states(self, landmarks) -> list[bool]:
        """Returns True/False for whether [Thumb, Index, Middle, Ring, Pinky] is extended."""
        states = []
        # Thumb: compare x or distance relative to IP joint
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        thumb_dist_tip = (thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2
        thumb_dist_mcp = (thumb_mcp.x - wrist.x)**2 + (thumb_mcp.y - wrist.y)**2
        states.append(thumb_dist_tip > thumb_dist_mcp)

        # 4 Fingers: compare tip y with pip y
        for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
            states.append(landmarks[tip_idx].y < landmarks[pip_idx].y)
        return states

    def is_pinching(self, landmarks, threshold: float = 0.35) -> bool:
        """Detects if thumb tip (4) and index tip (8) are pinched together."""
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        wrist = landmarks[0]
        middle_mcp = landmarks[9]

        pinch_dist = math.sqrt((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)
        hand_scale = math.sqrt((wrist.x - middle_mcp.x)**2 + (wrist.y - middle_mcp.y)**2)
        if hand_scale > 0.001:
            return (pinch_dist / hand_scale) < threshold
        return False

    def draw_skeleton(self, frame: np.ndarray, hand_landmarks_list, show_details: bool = True):
        h, w, _ = frame.shape
        for hand_idx, landmarks in enumerate(hand_landmarks_list):
            points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

            # Draw bones
            for p1, p2 in HAND_CONNECTIONS:
                pt1, pt2 = points[p1], points[p2]
                cv2.line(frame, pt1, pt2, (40, 220, 120), 2, cv2.LINE_AA)

            # Draw joints
            for idx, pt in enumerate(points):
                if idx in FINGER_TIPS:
                    cv2.circle(frame, pt, 6, (0, 240, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 8, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, pt, 4, (0, 180, 255), -1, cv2.LINE_AA)

            if show_details:
                # Show finger states
                finger_states = self.get_finger_states(landmarks)
                pinching = self.is_pinching(landmarks)
                wrist_pt = points[0]
                status_text = " | ".join(
                    f"{name[0]}:{'+' if ext else '-'}" for name, ext in zip(FINGER_NAMES, finger_states)
                )
                if pinching:
                    status_text += " [PINCH]"
                cv2.putText(
                    frame, status_text,
                    (max(10, wrist_pt[0] - 60), min(h - 10, wrist_pt[1] + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
                )


def run_live_recognizer(
    camera_index: int = 0,
    model_path: Path = DEFAULT_MODEL,
    task_path: Path = DEFAULT_TASK,
    conf_threshold: float = 0.45,
    temporal_window: int = 15,
):
    print("=" * 60)
    print("  SAMBUT LIVE HAND & FINGER BISINDO SIGN RECOGNIZER")
    print("=" * 60)
    print(f"  Model: {model_path}")
    print(f"  Hand Landmarker: {task_path}")
    print(f"  Threshold: {conf_threshold}")
    print("  Press 'q' to quit, 'd' to toggle landmarks, 'c' to clear history")
    print("=" * 60)

    # Initialize Hand Tracker
    hand_tracker = LiveHandTracker(task_path)

    # Initialize YOLO Model
    yolo_model = None
    if model_path.is_file():
        try:
            yolo_model = YOLO(str(model_path))
            print("[YOLO] Model loaded successfully.")
        except Exception as e:
            print(f"[YOLO] Warning: Could not load YOLO model: {e}")
    else:
        print(f"[YOLO] Warning: Model file not found at {model_path}")

    # Open Camera
    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        test_cap = cv2.VideoCapture(camera_index, backend)
        if test_cap.isOpened():
            ret, test_frame = test_cap.read()
            if ret and test_frame is not None:
                cap = test_cap
                break
            test_cap.release()

    if cap is None:
        print(f"Error: Could not open camera {camera_index}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    history = deque(maxlen=temporal_window)
    show_landmarks = True
    fps_time = time.perf_counter()
    fps = 0.0

    cv2.namedWindow("SAMBUT Live Sign & Finger Tracker", cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Mirror view for natural interaction
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Calculate FPS
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_time, 1e-5))
            fps_time = now

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 1. MediaPipe Hand Landmark Processing
            detection_result = hand_tracker.process_frame(rgb_frame)
            hands_detected = 0
            if detection_result and detection_result.hand_landmarks:
                hands_detected = len(detection_result.hand_landmarks)
                if show_landmarks:
                    hand_tracker.draw_skeleton(frame, detection_result.hand_landmarks, show_details=True)

            # 2. YOLO Sign Classification
            current_sign = "UNKNOWN"
            current_conf = 0.0
            detected_box = None

            if yolo_model is not None:
                results = yolo_model.predict(
                    frame, imgsz=320, conf=conf_threshold, device="cpu", verbose=False
                )
                if results and len(results) > 0:
                    res = results[0]
                    candidates = []
                    for cls_id, conf, box in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
                        label = str(yolo_model.names[int(cls_id)]).strip().casefold()
                        if label in TARGETS:
                            candidates.append((label, float(conf), box))
                    if candidates:
                        best_label, best_conf, best_box = max(candidates, key=lambda x: x[1])
                        current_sign = best_label
                        current_conf = best_conf
                        detected_box = best_box

            history.append((current_sign, current_conf))

            # 3. Temporal Smoothing Consensus
            valid_votes = [sign for sign, conf in history if sign != "UNKNOWN"]
            consensus_label = "Menunggu isyarat…"
            consensus_color = (180, 180, 180)
            avg_conf = 0.0

            if valid_votes:
                counts = Counter(valid_votes)
                most_common, count = counts.most_common(1)[0]
                if count >= max(3, temporal_window // 3):
                    consensus_label = TARGETS.get(most_common, most_common.upper())
                    matching_confs = [conf for sign, conf in history if sign == most_common]
                    avg_conf = sum(matching_confs) / len(matching_confs)
                    consensus_color = (0, 255, 120) if most_common == "iya" else (0, 120, 255) if most_common == "tidak" else (255, 200, 0)

            # 4. Draw UI Overlays
            # Top banner
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

            # Status and Detection Info
            cv2.putText(frame, f"SAMBUT Sign AI | {fps:.1f} FPS", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Tangan: {hands_detected} terdeteksi | Landmark: {'ON' if show_landmarks else 'OFF'}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 240), 1, cv2.LINE_AA)

            # Consensus Result Card
            card_x = w - 420
            cv2.rectangle(overlay, (card_x - 10, 10), (w - 15, 110), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (card_x - 10, 10), (w - 15, 110), consensus_color, 2)

            cv2.putText(frame, "Hasil Prediksi BISINDO:", (card_x, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, consensus_label, (card_x, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, consensus_color, 2, cv2.LINE_AA)
            if avg_conf > 0:
                cv2.putText(frame, f"Akurasi: {avg_conf * 100:.1f}%", (card_x, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

            # Draw target bounding box if detected
            if detected_box is not None:
                bx1, by1, bx2, by2 = [int(v) for v in detected_box]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), consensus_color, 2)
                cv2.putText(frame, f"{current_sign.upper()} {current_conf:.2f}", (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, consensus_color, 2, cv2.LINE_AA)

            # Bottom guide
            cv2.putText(frame, "Posisikan tangan di area panduan | Isyarat: [Iya] [Tidak] [Tolong]", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

            cv2.imshow("SAMBUT Live Sign & Finger Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                show_landmarks = not show_landmarks
            elif key == ord("c"):
                history.clear()
            elif key == ord("s"):
                snap_path = ROOT / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(snap_path), frame)
                print(f"[Snapshot] Saved to {snap_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live camera finger tracking and BISINDO sign recognizer.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--threshold", type=float, default=0.45, help="Confidence threshold (default 0.45)")
    parser.add_argument("--window", type=int, default=15, help="Temporal smoothing window size (default 15)")
    args = parser.parse_args()
    run_live_recognizer(camera_index=args.camera, conf_threshold=args.threshold, temporal_window=args.window)
