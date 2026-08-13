from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException, Request, WebSocket, WebSocketDisconnect

from api.domain import PredictionStatus, Role, WorkflowState
from api.inference import InvalidModelInputError, ModelUnavailableError
from api.schemas import (
    CreateSessionResponse,
    EventResponse,
    JoinSessionRequest,
    JoinSessionResponse,
    SessionEventRequest,
    SessionSignPredictionRequest,
    SessionSnapshot,
    SignConfirmationRequest,
    SignConfirmationResponse,
    SignPredictionResponse,
)
from api.sessions import SessionServiceError
from api.workflow import PURPOSE_STATES

router = APIRouter(prefix="/sessions", tags=["R0 sessions"])


def _token(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=403, detail={"code": "INVALID_ROLE", "message": "Bearer token required"})
    return authorization.removeprefix("Bearer ").strip()


def _raise(exc: SessionServiceError) -> None:
    detail = {"code": exc.code, "message": exc.message}
    if exc.snapshot is not None:
        detail["snapshot"] = exc.snapshot.model_dump(mode="json")
    raise HTTPException(status_code=exc.status_code, detail=detail)


@router.post("", response_model=CreateSessionResponse, status_code=201)
async def create_session(request: Request):
    session = request.app.state.sessions.create()
    return CreateSessionResponse(
        session_id=session.session_id,
        staff_token=session.staff_token,
        join_code=session.join_code,
        expires_at=session.expires_at,
        snapshot=request.app.state.sessions.snapshot(session),
    )


@router.post("/{session_id}/join", response_model=JoinSessionResponse)
async def join_session(session_id: str, body: JoinSessionRequest, request: Request):
    try:
        session = request.app.state.sessions.join(session_id, body.join_code)
        return JoinSessionResponse(
            user_token=session.user_token,
            snapshot=request.app.state.sessions.snapshot(session),
        )
    except SessionServiceError as exc:
        _raise(exc)


@router.get("/{session_id}", response_model=SessionSnapshot)
async def get_session(session_id: str, request: Request, authorization: str | None = Header(default=None)):
    try:
        session, _ = request.app.state.sessions.authenticate(session_id, _token(authorization))
        return request.app.state.sessions.snapshot(session)
    except SessionServiceError as exc:
        _raise(exc)


@router.post("/{session_id}/events", response_model=EventResponse)
async def post_event(
    session_id: str,
    body: SessionEventRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    try:
        snapshot, duplicate = request.app.state.sessions.apply_event(
            session_id,
            _token(authorization),
            body.event_type,
            body.client_event_id,
            body.expected_version,
            body.payload,
        )
        await request.app.state.websockets.broadcast(session_id, snapshot)
        return EventResponse(snapshot=snapshot, duplicate=duplicate)
    except SessionServiceError as exc:
        _raise(exc)


@router.post("/{session_id}/sign/predict", response_model=SignPredictionResponse)
async def predict_sign(
    session_id: str,
    body: SessionSignPredictionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    try:
        session, role = request.app.state.sessions.authenticate(session_id, _token(authorization))
        if role is not Role.USER:
            raise SessionServiceError("INVALID_ROLE", "Only the user can submit a sign", 403)
        if session.workflow_state not in PURPOSE_STATES:
            raise SessionServiceError("INVALID_TRANSITION", "No purpose question is active", 409)
        if session.version != body.expected_version:
            raise SessionServiceError("INVALID_TRANSITION", "Client state is stale", 409, request.app.state.sessions.snapshot(session))
        inference = request.app.state.sign_inference
        if not inference.is_ready():
            return SignPredictionResponse(
                status=PredictionStatus.MODEL_UNAVAILABLE,
                intent=None,
                confidence=None,
                latency_ms=None,
            )
        if inference.input_mode == "frames":
            if body.frames is None:
                raise InvalidModelInputError("The configured detector requires JPEG frames")
            prediction = inference.predict_frames(body.frames)
        elif body.landmarks is not None:
            import numpy as np
            landmarks = np.asarray([frame.root for frame in body.landmarks], dtype=np.float32)
            prediction = inference.predict(landmarks)
        else:
            from api.frame_pipeline import frames_to_landmarks
            landmarks = frames_to_landmarks(body.frames or [])
            prediction = inference.predict(landmarks)
        if prediction.status is PredictionStatus.UNKNOWN:
            snapshot = request.app.state.sessions.record_unknown(session)
            await request.app.state.websockets.broadcast(session_id, snapshot)
            return SignPredictionResponse(
                status=prediction.status,
                intent=prediction.intent,
                confidence=prediction.confidence,
                latency_ms=prediction.latency_ms,
            )
        prediction_id = request.app.state.sessions.save_prediction(
            session, prediction.intent, prediction.confidence, prediction.latency_ms
        )
        return SignPredictionResponse(
            status=prediction.status,
            intent=prediction.intent,
            confidence=prediction.confidence,
            latency_ms=prediction.latency_ms,
            prediction_id=prediction_id,
        )
    except SessionServiceError as exc:
        _raise(exc)
    except InvalidModelInputError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_MODEL_INPUT", "message": str(exc)}) from exc
    except ModelUnavailableError:
        return SignPredictionResponse(
            status=PredictionStatus.MODEL_UNAVAILABLE,
            intent=None,
            confidence=None,
            latency_ms=None,
        )


@router.post("/{session_id}/sign/confirm", response_model=SignConfirmationResponse)
async def confirm_sign(
    session_id: str,
    body: SignConfirmationRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    try:
        snapshot, intent, duplicate = request.app.state.sessions.confirm_prediction(
            session_id,
            _token(authorization),
            body.prediction_id,
            body.client_event_id,
            body.expected_version,
        )
        await request.app.state.websockets.broadcast(session_id, snapshot)
        return SignConfirmationResponse(snapshot=snapshot, accepted_intent=intent, duplicate=duplicate)
    except SessionServiceError as exc:
        _raise(exc)


@router.websocket("/{session_id}/ws")
async def session_websocket(websocket: WebSocket, session_id: str, token: str):
    sessions = websocket.app.state.sessions
    manager = websocket.app.state.websockets
    try:
        _, role = sessions.authenticate(session_id, token)
    except SessionServiceError:
        await websocket.close(code=4403)
        return
    await manager.connect(session_id, websocket)
    snapshot = sessions.set_presence(session_id, token, True)
    await manager.broadcast(session_id, snapshot)
    try:
        while True:
            message = await asyncio.wait_for(websocket.receive_text(), timeout=30)
            if message == "ping":
                await websocket.send_text("pong")
    except asyncio.TimeoutError:
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(session_id, websocket)
        try:
            snapshot = sessions.set_presence(session_id, token, False)
            await manager.broadcast(session_id, snapshot)
        except SessionServiceError:
            pass
