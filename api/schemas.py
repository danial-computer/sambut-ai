from pydantic import BaseModel, Field, RootModel
from typing import List, Optional

class LandmarkFrame(RootModel):
    root: List[float] = Field(..., min_length=261, max_length=261, description="A single frame's landmarks (length TOTAL_FEATURE_DIM)")

class SignPredictionRequest(BaseModel):
    session_id: str
    landmarks: List[LandmarkFrame] = Field(..., description="The sequence of frames")

class SignPredictionResponse(BaseModel):
    status: str
    intent: str
    confidence: float
    is_reliable: bool
    session_id: str

class SpeechParseRequest(BaseModel):
    session_id: str
    text: str
    context: Optional[str] = None

class SpeechParseResponse(BaseModel):
    status: str
    intent: str
    confidence: float
    matched_keywords: List[str]
    session_id: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    supported_intents: List[str]
