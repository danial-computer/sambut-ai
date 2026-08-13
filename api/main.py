from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.inference import SignLanguageInference
from api.routers import session_router, sign_router
from api.schemas import HealthResponse, ReadyResponse
from api.sessions import SessionService
from api.websocket_manager import WebSocketManager
from config import API_HOST, API_PORT, API_PREFIX, CORS_ORIGINS, MAX_REQUEST_BYTES

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sign_inference = SignLanguageInference()
    app.state.sessions = SessionService()
    app.state.websockets = WebSocketManager()
    yield


app = FastAPI(
    title="SAMBUT R0 service",
    description="Server-authoritative R0 workflow and fail-closed sign recognition",
    version="0.3.0-p82",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def request_size_limit(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_REQUEST_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": {"code": "INVALID_MODEL_INPUT", "message": "Request is too large"}},
        )
    return await call_next(request)


app.include_router(session_router.router, prefix=API_PREFIX)
app.include_router(sign_router.router, prefix=API_PREFIX)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    inference = app.state.sign_inference
    return HealthResponse(
        status="ok",
        model_loaded=inference.is_ready(),
        model_version=inference.model_version,
        model_sha256=inference.model_sha256,
        version="0.3.0-p82",
        supported_intents=["SIGN_YES", "SIGN_NO", "SIGN_HELP", "SIGN_UNKNOWN"],
        inference_backend=inference.backend_type,
        model_id=inference.model_id,
    )


@app.get("/ready", response_model=ReadyResponse, status_code=200)
async def ready_check():
    inference = app.state.sign_inference
    return ReadyResponse(
        ready=inference.is_ready(),
        reason=None if inference.is_ready() else inference.load_error,
    )


if __name__ == "__main__":
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT)
