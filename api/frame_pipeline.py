from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np

from api.inference import InvalidModelInputError
from config import SEQUENCE_LENGTH
from pipeline.landmark_extractor import LandmarkExtractor

MAX_FRAME_BYTES = 500_000


def frames_to_landmarks(frames: list[str]) -> np.ndarray:
    if len(frames) != SEQUENCE_LENGTH:
        raise InvalidModelInputError(f"Expected {SEQUENCE_LENGTH} frames, got {len(frames)}")

    decoded: list[np.ndarray] = []
    for frame in frames:
        if not frame.startswith("data:image/jpeg;base64,"):
            raise InvalidModelInputError("Frames must be JPEG data URLs")
        try:
            payload = base64.b64decode(frame.split(",", 1)[1], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidModelInputError("Frame is not valid base64") from exc
        if not payload or len(payload) > MAX_FRAME_BYTES:
            raise InvalidModelInputError("Frame size is invalid")
        bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise InvalidModelInputError("Frame is not a valid JPEG image")
        decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    extractor = LandmarkExtractor()
    if not extractor.has_solutions:
        raise InvalidModelInputError("MediaPipe Holistic preprocessing is unavailable")
    with extractor:
        return extractor.extract_sequence(decoded).astype(np.float32)
