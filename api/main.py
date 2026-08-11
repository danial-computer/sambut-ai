import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

from config import (
    API_PREFIX,
    CORS_ORIGINS,
    INTENT_CLASSES,
    CHECKPOINTS_DIR,
    API_HOST,
    API_PORT
)
from api.routers import sign_router, speech_router
from api.schemas import HealthResponse
from api.inference import SignLanguageInference, SpeechIntentParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Initializing inference engines...")
    # Support both .keras (new format) and .h5 (legacy format)
    model_path = None
    if os.path.exists(CHECKPOINTS_DIR):
        for ext in ['best_model.keras', 'best_model.h5']:
            candidate = os.path.join(CHECKPOINTS_DIR, ext)
            if os.path.exists(candidate):
                model_path = candidate
                break
        
    app.state.sign_inference = SignLanguageInference(model_path=model_path)
    app.state.speech_parser = SpeechIntentParser()
    logger.info("Engines initialized.")
    
    yield
    # Shutdown
    logger.info("Shutting down...")

app = FastAPI(
    title="SAMBUT AI API",
    description="AI/ML Backend for BISINDO Sign Language Recognition at Puskesmas",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sign_router.router, prefix=API_PREFIX)
app.include_router(speech_router.router, prefix=API_PREFIX)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    model_loaded = app.state.sign_inference.is_ready()
    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        version="0.1.0",
        supported_intents=INTENT_CLASSES
    )

if __name__ == "__main__":
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=True)
