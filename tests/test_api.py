"""
Tests for SAMBUT FastAPI endpoints.
Run with: pytest tests/test_api.py -v
"""

import sys
import pytest
import numpy as np
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ──────────────────────────────────────────────
# Health Check
# ──────────────────────────────────────────────
class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
        assert "supported_intents" in data

    def test_health_lists_all_intents(self, client):
        response = client.get("/health")
        data = response.json()
        expected_intents = ["YA", "TIDAK", "TERIMA_KASIH", "SAKIT", "TOLONG"]
        assert data["supported_intents"] == expected_intents


# ──────────────────────────────────────────────
# Sign Language Prediction
# ──────────────────────────────────────────────
class TestSignPrediction:
    """Tests for POST /api/v1/sign/predict."""

    def _make_dummy_landmarks(self, num_frames: int = 30, feature_dim: int = 261):
        """Create dummy landmark data for testing."""
        return {
            "session_id": "test_session_001",
            "landmarks": [
                [float(x) for x in np.random.rand(feature_dim)]
                for _ in range(num_frames)
            ],
        }

    def test_predict_returns_200(self, client):
        payload = self._make_dummy_landmarks()
        response = client.post("/api/v1/sign/predict", json=payload)
        assert response.status_code == 200

    def test_predict_response_structure(self, client):
        payload = self._make_dummy_landmarks()
        response = client.post("/api/v1/sign/predict", json=payload)
        data = response.json()
        assert "status" in data
        assert "intent" in data
        assert "confidence" in data
        assert "is_reliable" in data
        assert "session_id" in data

    def test_predict_returns_valid_intent(self, client):
        payload = self._make_dummy_landmarks()
        response = client.post("/api/v1/sign/predict", json=payload)
        data = response.json()
        valid_intents = ["YA", "TIDAK", "TERIMA_KASIH", "SAKIT", "TOLONG", "UNKNOWN"]
        assert data["intent"] in valid_intents

    def test_predict_confidence_range(self, client):
        payload = self._make_dummy_landmarks()
        response = client.post("/api/v1/sign/predict", json=payload)
        data = response.json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_preserves_session_id(self, client):
        payload = self._make_dummy_landmarks()
        payload["session_id"] = "my_custom_session"
        response = client.post("/api/v1/sign/predict", json=payload)
        data = response.json()
        assert data["session_id"] == "my_custom_session"

    def test_predict_empty_landmarks_fails(self, client):
        payload = {"session_id": "test", "landmarks": []}
        response = client.post("/api/v1/sign/predict", json=payload)
        assert response.status_code in [400, 422]

    def test_predict_wrong_feature_dim_fails(self, client):
        payload = {
            "session_id": "test",
            "landmarks": [[0.1, 0.2, 0.3]],  # Wrong dimension
        }
        response = client.post("/api/v1/sign/predict", json=payload)
        assert response.status_code in [400, 422]


# ──────────────────────────────────────────────
# Speech Parsing
# ──────────────────────────────────────────────
class TestSpeechParsing:
    """Tests for POST /api/v1/speech/parse."""

    def test_parse_returns_200(self, client):
        payload = {"session_id": "test", "text": "ada keluhan apa?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        assert response.status_code == 200

    def test_parse_response_structure(self, client):
        payload = {"session_id": "test", "text": "ada keluhan apa?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert "status" in data
        assert "intent" in data
        assert "confidence" in data
        assert "matched_keywords" in data
        assert "session_id" in data

    def test_parse_detects_keluhan_intent(self, client):
        payload = {"session_id": "test", "text": "ada keluhan apa yang dirasakan?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["intent"] == "TANYA_KELUHAN"
        assert data["confidence"] > 0.0

    def test_parse_detects_bpjs_intent(self, client):
        payload = {"session_id": "test", "text": "apakah pakai BPJS atau umum?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["intent"] == "TANYA_BPJS"

    def test_parse_detects_status_pasien_intent(self, client):
        payload = {"session_id": "test", "text": "apakah sudah pernah berobat di sini?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["intent"] == "TANYA_STATUS_PASIEN"

    def test_parse_unknown_text(self, client):
        payload = {"session_id": "test", "text": "cuaca hari ini cerah sekali"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["intent"] == "UNKNOWN"
        assert data["confidence"] == 0.0

    def test_parse_preserves_session_id(self, client):
        payload = {"session_id": "sesi_123", "text": "ada keluhan?"}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["session_id"] == "sesi_123"

    def test_parse_empty_text(self, client):
        payload = {"session_id": "test", "text": ""}
        response = client.post("/api/v1/speech/parse", json=payload)
        data = response.json()
        assert data["intent"] == "UNKNOWN"


# ──────────────────────────────────────────────
# CORS
# ──────────────────────────────────────────────
class TestCORS:
    """Tests for CORS configuration."""

    def test_cors_allows_localhost_3000(self, client):
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
