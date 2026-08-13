from __future__ import annotations

from fastapi import APIRouter, Request

from api.domain import PredictionStatus
from api.schemas import LegacySignPredictionRequest, SignPredictionResponse

router = APIRouter(prefix="/sign", tags=["R0 inference"])


@router.post("/predict", response_model=SignPredictionResponse)
async def predict_sign(body: LegacySignPredictionRequest, request: Request):
    """Compatibility endpoint. It is intentionally fail-closed without a valid R0 bundle."""
    inference = request.app.state.sign_inference
    if not inference.is_ready():
        return SignPredictionResponse(
            status=PredictionStatus.MODEL_UNAVAILABLE,
            intent=None,
            confidence=None,
            latency_ms=None,
        )
    import numpy as np
    prediction = inference.predict(np.asarray([frame.root for frame in body.landmarks], dtype=np.float32))
    return SignPredictionResponse(
        status=prediction.status,
        intent=prediction.intent,
        confidence=prediction.confidence,
        latency_ms=prediction.latency_ms,
    )
