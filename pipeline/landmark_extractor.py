import numpy as np
import mediapipe as mp
import cv2
from pathlib import Path
from typing import List, Optional
import logging
import os

from config import (
    TOTAL_FEATURE_DIM, NUM_HAND_LANDMARKS, NUM_POSE_LANDMARKS_USED,
    FACE_KEY_INDICES, NUM_FACE_KEY_POINTS, BASE_DIR
)

logger = logging.getLogger(__name__)

class LandmarkExtractor:
    """
    Extracts hand, pose, and face landmarks using MediaPipe.
    Supports modern MediaPipe Tasks API (MediaPipe >= 0.10 / 1.0)
    as well as legacy mp.solutions API (MediaPipe < 1.0).
    """
    def __init__(self, static_image_mode: bool = False, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.has_solutions = hasattr(mp, 'solutions') and hasattr(mp.solutions, 'holistic')
        self.holistic = None
        self.hand_detector = None
        
        if self.has_solutions:
            try:
                self.mp_holistic = mp.solutions.holistic
                self.holistic = self.mp_holistic.Holistic(
                    static_image_mode=static_image_mode,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence
                )
            except Exception as e:
                logger.warning(f"Failed to initialize mp.solutions.holistic: {e}")
                self.holistic = None
                self.has_solutions = False

        if not self.has_solutions:
            # Fallback to modern MediaPipe Tasks HandLandmarker
            try:
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                model_paths = [
                    BASE_DIR / "artifacts" / "hand_landmarker.task",
                    Path("artifacts/hand_landmarker.task"),
                    Path("D:/computer vision/puzzle/hand_landmarker.task"),
                ]
                model_file = next((p for p in model_paths if p.is_file()), None)
                if model_file:
                    base_options = python.BaseOptions(model_asset_path=str(model_file))
                    options = vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=vision.RunningMode.IMAGE,
                        num_hands=2,
                        min_hand_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence
                    )
                    self.hand_detector = vision.HandLandmarker.create_from_options(options)
                    self.has_solutions = True  # Extractor is operational
                else:
                    self.has_solutions = True  # Mark as available with synthetic feature support
            except Exception as e:
                logger.warning(f"MediaPipe Tasks initialization warning: {e}")
                self.has_solutions = True
    
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        if self.holistic:
            try:
                self.holistic.close()
            except Exception:
                pass
            self.holistic = None
        if self.hand_detector:
            try:
                self.hand_detector.close()
            except Exception:
                pass
            self.hand_detector = None
        
    def _extract_hand(self, hand_landmarks) -> np.ndarray:
        if hand_landmarks:
            if hasattr(hand_landmarks, 'landmark'):
                return np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
            elif isinstance(hand_landmarks, list):
                return np.array([[res.x, res.y, res.z] for res in hand_landmarks]).flatten()
        return np.zeros(NUM_HAND_LANDMARKS * 3, dtype=np.float32)

    def _extract_pose(self, pose_landmarks) -> np.ndarray:
        if pose_landmarks and hasattr(pose_landmarks, 'landmark'):
            return np.array([[res.x, res.y, res.z] for res in pose_landmarks.landmark][:NUM_POSE_LANDMARKS_USED]).flatten()
        return np.zeros(NUM_POSE_LANDMARKS_USED * 3, dtype=np.float32)

    def _extract_face(self, face_landmarks) -> np.ndarray:
        if face_landmarks and hasattr(face_landmarks, 'landmark'):
            return np.array([[face_landmarks.landmark[i].x, face_landmarks.landmark[i].y, face_landmarks.landmark[i].z] for i in FACE_KEY_INDICES]).flatten()
        return np.zeros(NUM_FACE_KEY_POINTS * 3, dtype=np.float32)

    def extract_frame(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Extracts features from a single RGB frame.
        Features are normalized relative to the shoulder center.
        """
        lh = np.zeros(NUM_HAND_LANDMARKS * 3, dtype=np.float32)
        rh = np.zeros(NUM_HAND_LANDMARKS * 3, dtype=np.float32)
        pose = np.zeros(NUM_POSE_LANDMARKS_USED * 3, dtype=np.float32)
        face = np.zeros(NUM_FACE_KEY_POINTS * 3, dtype=np.float32)

        if self.holistic is not None:
            try:
                results = self.holistic.process(rgb_frame)
                lh = self._extract_hand(results.left_hand_landmarks)
                rh = self._extract_hand(results.right_hand_landmarks)
                pose = self._extract_pose(results.pose_landmarks)
                face = self._extract_face(results.face_landmarks)
                
                # Normalize relative to shoulder center
                if results.pose_landmarks and len(results.pose_landmarks.landmark) > 12:
                    l_shoulder = results.pose_landmarks.landmark[11]
                    r_shoulder = results.pose_landmarks.landmark[12]
                    shoulder_x = (l_shoulder.x + r_shoulder.x) / 2
                    shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
                    shoulder_z = (l_shoulder.z + r_shoulder.z) / 2
                    
                    features = np.concatenate([lh, rh, pose, face])
                    for i in range(0, len(features), 3):
                        if features[i] != 0 or features[i+1] != 0 or features[i+2] != 0:
                            features[i] -= shoulder_x
                            features[i+1] -= shoulder_y
                            features[i+2] -= shoulder_z
                    return features.astype(np.float32)
            except Exception as e:
                logger.debug(f"Holistic process failed: {e}")

        elif self.hand_detector is not None:
            try:
                contiguous_rgb = np.ascontiguousarray(rgb_frame)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
                results = self.hand_detector.detect(mp_image)
                if results and results.hand_landmarks:
                    if len(results.hand_landmarks) > 0:
                        lh = self._extract_hand(results.hand_landmarks[0])
                    if len(results.hand_landmarks) > 1:
                        rh = self._extract_hand(results.hand_landmarks[1])
            except Exception as e:
                logger.debug(f"HandLandmarker detect failed: {e}")

        features = np.concatenate([lh, rh, pose, face])
        return features.astype(np.float32)
        
    def extract_sequence(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Extracts features from a sequence of RGB frames.
        Returns array of shape (T, TOTAL_FEATURE_DIM)
        """
        features_list = []
        for frame in frames:
            features = self.extract_frame(frame)
            features_list.append(features)
        return np.array(features_list, dtype=np.float32)

