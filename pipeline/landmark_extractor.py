import numpy as np
import mediapipe as mp
import cv2
from typing import List, Optional
import logging

from config import (
    TOTAL_FEATURE_DIM, NUM_HAND_LANDMARKS, NUM_POSE_LANDMARKS_USED,
    FACE_KEY_INDICES, NUM_FACE_KEY_POINTS
)

logger = logging.getLogger(__name__)

class LandmarkExtractor:
    """
    Extracts hand, pose, and face landmarks using MediaPipe.
    Supports both legacy mp.solutions API (MediaPipe < 1.0) 
    and fallback for environments without solutions module.
    """
    def __init__(self, static_image_mode: bool = False, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.has_solutions = hasattr(mp, 'solutions') and hasattr(mp.solutions, 'holistic')
        
        if self.has_solutions:
            self.mp_holistic = mp.solutions.holistic
            self.holistic = self.mp_holistic.Holistic(
                static_image_mode=static_image_mode,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            logger.warning("MediaPipe solutions module not found. Using fallback zero landmark extractor.")
            self.holistic = None
    
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.holistic:
            self.holistic.close()
        
    def _extract_hand(self, hand_landmarks) -> np.ndarray:
        if hand_landmarks:
            return np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
        else:
            return np.zeros(NUM_HAND_LANDMARKS * 3)

    def _extract_pose(self, pose_landmarks) -> np.ndarray:
        if pose_landmarks:
            return np.array([[res.x, res.y, res.z] for res in pose_landmarks.landmark][:NUM_POSE_LANDMARKS_USED]).flatten()
        else:
            return np.zeros(NUM_POSE_LANDMARKS_USED * 3)

    def _extract_face(self, face_landmarks) -> np.ndarray:
        if face_landmarks:
            return np.array([[face_landmarks.landmark[i].x, face_landmarks.landmark[i].y, face_landmarks.landmark[i].z] for i in FACE_KEY_INDICES]).flatten()
        else:
            return np.zeros(NUM_FACE_KEY_POINTS * 3)

    def extract_frame(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Extracts features from a single RGB frame.
        Features are normalized relative to the shoulder center.
        """
        if not self.has_solutions or self.holistic is None:
            return np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
            
        results = self.holistic.process(rgb_frame)
        
        lh = self._extract_hand(results.left_hand_landmarks)
        rh = self._extract_hand(results.right_hand_landmarks)
        pose = self._extract_pose(results.pose_landmarks)
        face = self._extract_face(results.face_landmarks)
        
        # Concatenate all features
        features = np.concatenate([lh, rh, pose, face])
        
        # Normalize relative to shoulder center
        if results.pose_landmarks and len(results.pose_landmarks.landmark) > 12:
            l_shoulder = results.pose_landmarks.landmark[11]
            r_shoulder = results.pose_landmarks.landmark[12]
            
            shoulder_x = (l_shoulder.x + r_shoulder.x) / 2
            shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
            shoulder_z = (l_shoulder.z + r_shoulder.z) / 2
            
            for i in range(0, len(features), 3):
                if features[i] != 0 or features[i+1] != 0 or features[i+2] != 0:
                    features[i] -= shoulder_x
                    features[i+1] -= shoulder_y
                    features[i+2] -= shoulder_z
                    
        return features
        
    def extract_sequence(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Extracts features from a sequence of RGB frames.
        Returns array of shape (T, TOTAL_FEATURE_DIM)
        """
        features_list = []
        for frame in frames:
            features = self.extract_frame(frame)
            features_list.append(features)
        return np.array(features_list)
