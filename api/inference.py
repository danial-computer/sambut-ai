from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import httpx

from api.domain import PredictionStatus, SignIntent
from config import DETECTOR_URL, MODEL_PATH, SEQUENCE_LENGTH, TOTAL_FEATURE_DIM

logger = logging.getLogger(__name__)

R0_CLASS_MAP = ["SIGN_YES", "SIGN_NO", "SIGN_HELP"]
FEATURE_SPEC_VERSION = "mediapipe-holistic-261-v1"
REQUIRED_BUNDLE_FILES = (
    "evaluation", "confusion_matrix", "dataset_manifest", "split_manifest", "scaler"
)


def validate_bundle_metadata(metadata: dict, bundle_dir: Path) -> None:
    if metadata.get("artifact_purpose") != "PRODUCTION":
        raise ValueError("artifact_purpose must be PRODUCTION; TEST_ONLY is forbidden")
    if metadata.get("class_map") != R0_CLASS_MAP:
        raise ValueError("class_map must exactly match the R0 production order")
    if metadata.get("feature_spec") != FEATURE_SPEC_VERSION:
        raise ValueError("feature_spec is incompatible")
    if metadata.get("input_shape") != [SEQUENCE_LENGTH, TOTAL_FEATURE_DIM]:
        raise ValueError("input_shape must be [30, 261]")
    for field in (
        "model_version", "model_sha256", "training_data_fingerprint", "created_at",
        "evaluation_protocol", "regional_variant", "validation_evidence_reference",
    ):
        if not str(metadata.get(field, "")).strip():
            raise ValueError(f"required metadata is missing: {field}")
    for field in ("model_sha256", "training_data_fingerprint"):
        value = str(metadata[field]).lower()
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{field} must be a SHA-256 hex digest")
    threshold = float(metadata["confidence_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    for field in REQUIRED_BUNDLE_FILES:
        filename = str(metadata.get(field, "")).strip()
        if not filename or not (bundle_dir / filename).is_file():
            raise ValueError(f"required bundle file is missing: {field}")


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

    def __init__(self, model_path: str | None = MODEL_PATH, detector_url: str | None = DETECTOR_URL):
        self.model = None
        self.scaler = None
        self.model_path: Path | None = None
        self.model_version: str | None = None
        self.model_sha256: str | None = None
        self.threshold: float | None = None
        self.load_error: str | None = "MODEL_NOT_CONFIGURED"
        self.input_mode = "landmarks"
        self.backend_type = "keras-landmark"
        self.detector_url: str | None = None
        self.model_id: str | None = None
        if detector_url:
            self._connect_detector(detector_url)
        elif model_path:
            self._load_bundle(Path(model_path))

    def _connect_detector(self, detector_url: str) -> None:
        try:
            base = detector_url.rstrip("/")
            response = httpx.get(f"{base}/health", timeout=10.0)
            response.raise_for_status()
            metadata = response.json()
            if metadata.get("ready") is not True:
                raise ValueError("detector health is not ready")
            self.detector_url = base
            self.input_mode = "frames"
            self.backend_type = "frame-detector-service"
            self.model_id = str(metadata["model_id"])
            self.model_version = self.model_id
            self.model_sha256 = str(metadata["model_sha256"])
            self.threshold = float(metadata["confidence_threshold"])
            self.load_error = None
        except Exception as exc:
            self.load_error = f"DETECTOR_UNAVAILABLE: {exc}"

    def _load_bundle(self, configured_path: Path) -> None:
        try:
            model_path = configured_path.resolve(strict=True)
            metadata_path = model_path.with_name("model_metadata.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            validate_bundle_metadata(metadata, model_path.parent)
            threshold = float(metadata["confidence_threshold"])

            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            expected_digest = str(metadata["model_sha256"]).lower()
            if digest != expected_digest:
                raise ValueError("model SHA256 does not match metadata")

            import joblib
            import keras

            model = keras.models.load_model(model_path)
            output_dim = int(model.output_shape[-1])
            if output_dim != len(R0_CLASS_MAP):
                raise ValueError(f"model output has {output_dim} classes, expected 3")
            if list(model.input_shape[1:]) != [SEQUENCE_LENGTH, TOTAL_FEATURE_DIM]:
                raise ValueError("model input shape is incompatible")
            scaler_path = model_path.with_name(str(metadata.get("scaler", "scaler.joblib")))
            scaler = joblib.load(scaler_path) if metadata.get("scaler") else None
            if getattr(scaler, "n_features_in_", None) != TOTAL_FEATURE_DIM:
                raise ValueError("scaler feature count is incompatible")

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
        return (self.detector_url is not None or self.model is not None) and self.threshold is not None

    def predict_frames(self, frames: list[str]) -> Prediction:
        if not self.is_ready() or not self.detector_url:
            raise ModelUnavailableError(self.load_error or "MODEL_UNAVAILABLE")
        started = perf_counter()
        try:
            response = httpx.post(f"{self.detector_url}/predict", json={"frames": frames}, timeout=45.0)
            if response.status_code == 422:
                raise InvalidModelInputError(str(response.json().get("detail", "Invalid frames")))
            response.raise_for_status()
            result = response.json()
        except InvalidModelInputError:
            raise
        except Exception as exc:
            raise ModelUnavailableError(f"DETECTOR_REQUEST_FAILED: {exc}") from exc
        status = PredictionStatus(result["status"])
        intent = SignIntent(result["intent"])
        return Prediction(status, intent, float(result.get("confidence") or 0.0), round((perf_counter() - started) * 1000))

    def predict(self, landmark_sequence) -> Prediction:
        import numpy as np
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
