from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from api.domain import PredictionStatus, SignIntent
from config import MODEL_PATH, SEQUENCE_LENGTH, TOTAL_FEATURE_DIM

logger = logging.getLogger(__name__)

R0_CLASS_MAP = ["SIGN_YES", "SIGN_NO", "SIGN_HELP"]
FEATURE_SPEC_VERSION = "mediapipe-holistic-261-v1"


class ModelUnavailableError(RuntimeError):
    pass


class InvalidModelInputError(ValueError):
    pass


@dataclass(frozen=True)
class Prediction:
    status: PredictionStatus
    intent: SignIntent
    confidence: float
    latency_ms: int


class SignLanguageInference:
    """Strict R0 artifact adapter. Absence or incompatibility always fails closed."""

    def __init__(self, model_path: str | None = MODEL_PATH):
        self.model = None
        self.scaler = None
        self.model_path: Path | None = None
        self.model_version: str | None = None
        self.model_sha256: str | None = None
        self.threshold: float | None = None
        self.load_error: str | None = "MODEL_NOT_CONFIGURED"
        if model_path:
            self._load_bundle(Path(model_path))

    def _load_bundle(self, configured_path: Path) -> None:
        try:
            model_path = configured_path.resolve(strict=True)
            metadata_path = model_path.with_name("model_metadata.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("class_map") != R0_CLASS_MAP:
                raise ValueError("class_map must exactly match the R0 production order")
            if metadata.get("feature_spec") != FEATURE_SPEC_VERSION:
                raise ValueError("feature_spec is incompatible")
            threshold = float(metadata["confidence_threshold"])
            if not 0.0 < threshold < 1.0:
                raise ValueError("confidence_threshold must be between 0 and 1")

            import keras

            model = keras.models.load_model(model_path)
            output_dim = int(model.output_shape[-1])
            if output_dim != len(R0_CLASS_MAP):
                raise ValueError(f"model output has {output_dim} classes, expected 3")
            scaler_path = model_path.with_name(str(metadata.get("scaler", "scaler.joblib")))
            scaler = joblib.load(scaler_path) if metadata.get("scaler") else None

            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            expected_digest = str(metadata.get("model_sha256", "")).lower()
            if not expected_digest or digest != expected_digest:
                raise ValueError("model SHA256 is missing or does not match metadata")

            self.model = model
            self.scaler = scaler
            self.model_path = model_path
            self.model_version = str(metadata["model_version"])
            self.model_sha256 = digest
            self.threshold = threshold
            self.load_error = None
        except Exception as exc:
            logger.error("R0 model bundle rejected: %s", exc)
            self.model = None
            self.load_error = f"MODEL_BUNDLE_INVALID: {exc}"

    def is_ready(self) -> bool:
        return self.model is not None and self.threshold is not None

    def predict(self, landmark_sequence: np.ndarray) -> Prediction:
        if not self.is_ready():
            raise ModelUnavailableError(self.load_error or "MODEL_UNAVAILABLE")
        if landmark_sequence.shape != (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM):
            raise InvalidModelInputError(
                f"Expected shape ({SEQUENCE_LENGTH}, {TOTAL_FEATURE_DIM}), got {landmark_sequence.shape}"
            )
        if not np.isfinite(landmark_sequence).all():
            raise InvalidModelInputError("Input contains non-finite values")

        started = perf_counter()
        input_data = np.expand_dims(landmark_sequence.astype(np.float32), axis=0)
        if self.scaler is not None:
            count, timesteps, dimensions = input_data.shape
            input_data = self.scaler.transform(input_data.reshape(-1, dimensions)).reshape(
                count, timesteps, dimensions
            )
        probabilities = np.asarray(self.model.predict(input_data, verbose=0)[0], dtype=float)
        if probabilities.shape != (len(R0_CLASS_MAP),) or not np.isfinite(probabilities).all():
            raise RuntimeError("Model returned an invalid probability vector")
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        latency_ms = max(0, round((perf_counter() - started) * 1000))
        if confidence < float(self.threshold):
            return Prediction(PredictionStatus.UNKNOWN, SignIntent.SIGN_UNKNOWN, confidence, latency_ms)
        return Prediction(PredictionStatus.MATCHED, SignIntent(R0_CLASS_MAP[index]), confidence, latency_ms)
