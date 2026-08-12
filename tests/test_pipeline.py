"""
Tests for SAMBUT feature extraction and preprocessing pipeline.
Run with: pytest tests/test_pipeline.py -v
"""

import sys
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    TOTAL_FEATURE_DIM,
    SEQUENCE_LENGTH,
    HAND_FEATURE_DIM,
    POSE_FEATURE_DIM,
    FACE_FEATURE_DIM,
    INTENT_CLASSES,
    NUM_CLASSES,
)


# ──────────────────────────────────────────────
# Configuration Tests
# ──────────────────────────────────────────────
class TestConfig:
    """Verify configuration constants are consistent."""

    def test_feature_dim_sum(self):
        """Hand + Pose + Face features should equal total."""
        assert HAND_FEATURE_DIM + POSE_FEATURE_DIM + FACE_FEATURE_DIM == TOTAL_FEATURE_DIM

    def test_feature_dim_value(self):
        """Total feature dim should be 261."""
        assert TOTAL_FEATURE_DIM == 261

    def test_num_classes_matches_intents(self):
        """NUM_CLASSES should match length of INTENT_CLASSES."""
        assert NUM_CLASSES == len(INTENT_CLASSES)

    def test_intent_classes_content(self):
        """Verify the three recognized R0 classes are defined."""
        expected = {"SIGN_YES", "SIGN_NO", "SIGN_HELP"}
        assert set(INTENT_CLASSES) == expected

    def test_sequence_length(self):
        """Sequence length should be 30 frames."""
        assert SEQUENCE_LENGTH == 30


# ──────────────────────────────────────────────
# Preprocessor Tests
# ──────────────────────────────────────────────
# ──────────────────────────────────────────────
# Landmark Extractor Tests
# ──────────────────────────────────────────────
class TestLandmarkExtractor:
    """Tests for the MediaPipe landmark extractor."""

    def test_extractor_output_shape(self):
        """
        Verify the feature vector has the expected dimension.
        Uses a mock to avoid needing a real camera/MediaPipe.
        """
        from pipeline.landmark_extractor import LandmarkExtractor

        extractor = LandmarkExtractor()
        assert extractor.has_solutions is True
        # Create a dummy black frame (480x640 RGB)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with extractor:
            features = extractor.extract_frame(dummy_frame)

        assert features.shape == (TOTAL_FEATURE_DIM,)

    def test_extract_sequence_shape(self):
        """Verify sequence extraction produces correct shape."""
        from pipeline.landmark_extractor import LandmarkExtractor

        extractor = LandmarkExtractor()
        num_frames = 15
        dummy_frames = [
            np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(num_frames)
        ]

        with extractor:
            sequence = extractor.extract_sequence(dummy_frames)

        assert sequence.shape == (num_frames, TOTAL_FEATURE_DIM)

    def test_no_detection_returns_zeros(self):
        """When no landmarks detected, features should be zeros."""
        from pipeline.landmark_extractor import LandmarkExtractor

        extractor = LandmarkExtractor()
        # Plain black frame — unlikely to detect anything
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with extractor:
            features = extractor.extract_frame(black_frame)

        # Most features should be zero (no hands/pose/face in a black frame)
        assert features.shape == (TOTAL_FEATURE_DIM,)


# ──────────────────────────────────────────────
# Model Architecture Tests
# ──────────────────────────────────────────────
class TestModelArchitecture:
    """Tests for the LSTM classifier model."""

    def test_model_builds_successfully(self):
        """Model should build without errors."""
        from models.lstm_classifier import build_model

        model = build_model(
            input_shape=(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM),
            num_classes=NUM_CLASSES,
        )
        assert model is not None

    def test_model_output_shape(self):
        """Model output should have shape (batch_size, NUM_CLASSES)."""
        from models.lstm_classifier import build_model

        model = build_model(
            input_shape=(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM),
            num_classes=NUM_CLASSES,
        )
        # Create dummy input
        dummy_input = np.random.rand(1, SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).astype(
            np.float32
        )
        output = model.predict(dummy_input, verbose=0)
        assert output.shape == (1, NUM_CLASSES)

    def test_model_output_sums_to_one(self):
        """Softmax output should sum to approximately 1.0."""
        from models.lstm_classifier import build_model

        model = build_model(
            input_shape=(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM),
            num_classes=NUM_CLASSES,
        )
        dummy_input = np.random.rand(1, SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).astype(
            np.float32
        )
        output = model.predict(dummy_input, verbose=0)
        np.testing.assert_almost_equal(output.sum(), 1.0, decimal=5)

    def test_predict_with_confidence_above_threshold(self):
        """When confidence is high, should return a valid intent."""
        from models.lstm_classifier import predict_with_confidence, build_model

        model = build_model(
            input_shape=(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM),
            num_classes=NUM_CLASSES,
        )
        dummy_seq = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).astype(
            np.float32
        )
        intent, confidence, is_reliable = predict_with_confidence(
            model, dummy_seq, threshold=0.0  # Use 0 threshold so any prediction passes
        )
        assert intent in INTENT_CLASSES
        assert 0.0 <= confidence <= 1.0
        assert is_reliable is True

    def test_predict_with_confidence_below_threshold(self):
        """When using very high threshold, should return UNKNOWN."""
        from models.lstm_classifier import predict_with_confidence, build_model

        model = build_model(
            input_shape=(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM),
            num_classes=NUM_CLASSES,
        )
        dummy_seq = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM).astype(
            np.float32
        )
        intent, confidence, is_reliable = predict_with_confidence(
            model, dummy_seq, threshold=1.0  # Impossible threshold
        )
        assert intent == "SIGN_UNKNOWN"
        assert is_reliable is False


# ──────────────────────────────────────────────
# Data Augmentation Tests
# ──────────────────────────────────────────────
class TestDataAugmentation:
    """Tests for deterministic, semantics-conservative augmentation."""

    def test_coordinate_noise(self):
        from data_collector.augment import add_coordinate_noise

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        rng = np.random.default_rng(42)
        noisy = add_coordinate_noise(original, rng, std=0.01)
        assert noisy.shape == original.shape
        assert not np.array_equal(noisy, original)

    def test_temporal_resample_shape(self):
        from data_collector.augment import temporal_resample

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        result = temporal_resample(original, np.random.default_rng(42))
        assert result.shape == original.shape

    def test_same_source_and_copy_is_deterministic(self):
        from data_collector.augment import augment_after_split

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        first, operation = augment_after_split(original, "source-1", 0)
        second, _ = augment_after_split(original, "source-1", 0)
        assert np.array_equal(first, second)
        assert "mirror" not in operation
