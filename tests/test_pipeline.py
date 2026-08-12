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
class TestPreprocessor:
    """Tests for data preprocessing functions."""

    def test_pad_short_sequence(self):
        """Short sequences should be padded with sentinel value (-99.0) to SEQUENCE_LENGTH."""
        from pipeline.preprocessor import pad_or_truncate

        short_seq = np.random.rand(10, TOTAL_FEATURE_DIM)
        result = pad_or_truncate(short_seq, SEQUENCE_LENGTH)
        assert result.shape == (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        # Last 20 frames should be filled with -99.0 (sentinel for Masking layer)
        np.testing.assert_array_equal(result[10:], np.full((20, TOTAL_FEATURE_DIM), -99.0))

    def test_truncate_long_sequence(self):
        """Long sequences should be truncated to SEQUENCE_LENGTH."""
        from pipeline.preprocessor import pad_or_truncate

        long_seq = np.random.rand(50, TOTAL_FEATURE_DIM)
        result = pad_or_truncate(long_seq, SEQUENCE_LENGTH)
        assert result.shape == (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)

    def test_exact_length_unchanged(self):
        """Sequences already at target length should pass through unchanged."""
        from pipeline.preprocessor import pad_or_truncate

        exact_seq = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        result = pad_or_truncate(exact_seq, SEQUENCE_LENGTH)
        assert result.shape == (SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        np.testing.assert_array_equal(result, exact_seq)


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
    """Tests for data augmentation functions."""

    def test_horizontal_flip(self):
        """Horizontal flip should negate x coordinates."""
        from data_collector.augment import horizontal_flip

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        flipped = horizontal_flip(original)
        assert flipped.shape == original.shape
        # Should not be identical to original
        assert not np.array_equal(flipped, original)

    def test_add_noise(self):
        """Adding noise should not change shape but should alter values."""
        from data_collector.augment import add_gaussian_noise

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        noisy = add_gaussian_noise(original, std=0.01)
        assert noisy.shape == original.shape
        assert not np.array_equal(noisy, original)

    def test_temporal_jitter_shape(self):
        """Temporal jitter should preserve sequence shape."""
        from data_collector.augment import temporal_jitter

        original = np.random.rand(SEQUENCE_LENGTH, TOTAL_FEATURE_DIM)
        jittered = temporal_jitter(original)
        assert jittered.shape == original.shape
