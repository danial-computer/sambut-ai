from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, RootModel, model_validator

from api.domain import PredictionStatus, Purpose, RecoveryStatus, SignIntent, WorkflowState


class LandmarkFrame(RootModel[list[float]]):
    root: list[float] = Field(min_length=261, max_length=261)


class SessionSnapshot(BaseModel):
    session_id: str
    encounter_id: str
    encounter_number: int
    version: int
    workflow_state: WorkflowState
    resolved_purpose: Purpose | None
    active_question: str | None
    recovery_status: RecoveryStatus
    exact_text: str | None
    next_step: str | None
    next_step_acknowledged: bool
    staff_connected: bool
    user_connected: bool
    last_response: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


class CreateSessionResponse(BaseModel):
    session_id: str
    staff_token: str
    join_code: str
    expires_at: datetime
    snapshot: SessionSnapshot


class JoinSessionRequest(BaseModel):
    join_code: str = Field(min_length=6, max_length=12)


class JoinSessionResponse(BaseModel):
    user_token: str
    snapshot: SessionSnapshot


class SessionEventRequest(BaseModel):
    event_type: str = Field(min_length=3, max_length=64)
    client_event_id: str = Field(min_length=8, max_length=128)
    expected_version: int = Field(ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


class EventResponse(BaseModel):
    snapshot: SessionSnapshot
    duplicate: bool = False


class SessionSignPredictionRequest(BaseModel):
    client_event_id: str = Field(min_length=8, max_length=128)
    expected_version: int = Field(ge=0)
    landmarks: list[LandmarkFrame] | None = None
    frames: list[str] | None = None

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.landmarks is None) == (self.frames is None):
            raise ValueError("Provide exactly one of landmarks or frames")
        return self


class SignPredictionResponse(BaseModel):
    status: PredictionStatus
    intent: SignIntent | None
    confidence: float | None
    latency_ms: int | None
    prediction_id: str | None = None


class SignConfirmationRequest(BaseModel):
    prediction_id: str = Field(min_length=16, max_length=128)
    client_event_id: str = Field(min_length=8, max_length=128)
    expected_version: int = Field(ge=0)


class SignConfirmationResponse(BaseModel):
    snapshot: SessionSnapshot
    accepted_intent: SignIntent
    duplicate: bool = False


class LegacySignPredictionRequest(BaseModel):
    session_id: str
    landmarks: list[LandmarkFrame]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str | None
    model_sha256: str | None
    version: str
    supported_intents: list[str]
    inference_backend: str
    model_id: str | None


class ReadyResponse(BaseModel):
    ready: bool
    reason: str | None
