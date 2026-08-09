from fastapi import APIRouter, Request
from api.schemas import SpeechParseRequest, SpeechParseResponse
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/speech", tags=["Speech Intent Parsing"])

@router.post("/parse", response_model=SpeechParseResponse)
async def parse_speech(request: SpeechParseRequest, req: Request):
    parser = req.app.state.speech_parser
    
    intent, confidence, matched_keywords = parser.parse(request.text)
    
    logger.info(f"Speech parsed for session {request.session_id}: {intent} (conf: {confidence:.2f})")
    
    return SpeechParseResponse(
        status="success",
        intent=intent,
        confidence=confidence,
        matched_keywords=matched_keywords,
        session_id=request.session_id
    )
