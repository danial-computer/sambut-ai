from fastapi import APIRouter, HTTPException, Request
from api.schemas import SignPredictionRequest, SignPredictionResponse
import numpy as np
import logging
from config import SEQUENCE_LENGTH, TOTAL_FEATURE_DIM

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/sign", tags=["Sign Language"])

@router.post("/predict", response_model=SignPredictionResponse)
async def predict_sign(request: SignPredictionRequest, req: Request):
    inference_engine = req.app.state.sign_inference
    
    if not inference_engine.is_ready() and inference_engine.model_path is not None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    landmarks = [frame.root for frame in request.landmarks]
    
    if len(landmarks) != SEQUENCE_LENGTH:
        raise HTTPException(status_code=400, detail=f"Expected {SEQUENCE_LENGTH} frames, got {len(landmarks)}")
        
    try:
        landmark_array = np.array(landmarks, dtype=np.float32)
        intent, confidence, is_reliable = inference_engine.predict(landmark_array)
        
        logger.info(f"Sign prediction for session {request.session_id}: {intent} (conf: {confidence:.2f})")
        
        return SignPredictionResponse(
            status="success",
            intent=intent,
            confidence=confidence,
            is_reliable=is_reliable,
            session_id=request.session_id
        )
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
