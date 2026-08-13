from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
import secrets
from typing import Any


class Role(StrEnum):
    STAFF = "STAFF"
    USER = "USER"


class WorkflowState(StrEnum):
    SESSION_START = "SESSION_START"
    PURPOSE_TREATMENT_CHECK = "PURPOSE_TREATMENT_CHECK"
    PURPOSE_REFERRAL_CHECK = "PURPOSE_REFERRAL_CHECK"
    PURPOSE_ADMIN_CHECK = "PURPOSE_ADMIN_CHECK"
    IDENTITY_DOCUMENT = "IDENTITY_DOCUMENT"
    INSURANCE_DOCUMENT = "INSURANCE_DOCUMENT"
    NEXT_STEP = "NEXT_STEP"
    COMPLETE = "COMPLETE"


class Purpose(StrEnum):
    TREATMENT = "TREATMENT"
    REFERRAL = "REFERRAL"
    ADMIN_DOCUMENT = "ADMIN_DOCUMENT"


class SignIntent(StrEnum):
    SIGN_YES = "SIGN_YES"
    SIGN_NO = "SIGN_NO"
    SIGN_HELP = "SIGN_HELP"
    SIGN_UNKNOWN = "SIGN_UNKNOWN"


class PredictionStatus(StrEnum):
    MATCHED = "MATCHED"
    UNKNOWN = "UNKNOWN"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


class RecoveryStatus(StrEnum):
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    TEXT_FALLBACK = "TEXT_FALLBACK"
    HUMAN_HELP = "HUMAN_HELP"


ACTIVE_QUESTIONS = {
    WorkflowState.PURPOSE_TREATMENT_CHECK: "Apakah Anda datang untuk berobat?",
    WorkflowState.PURPOSE_REFERRAL_CHECK: "Apakah Anda ingin mengurus rujukan?",
    WorkflowState.PURPOSE_ADMIN_CHECK: "Apakah Anda ingin mengurus surat/dokumen?",
}


@dataclass
class PendingPrediction:
    prediction_id: str
    state: WorkflowState
    intent: SignIntent
    confidence: float
    latency_ms: int


@dataclass
class Session:
    session_id: str
    staff_token: str
    user_token: str
    join_code: str
    workflow_state: WorkflowState
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    version: int = 0
    resolved_purpose: Purpose | None = None
    recovery_status: RecoveryStatus = RecoveryStatus.NONE
    exact_text: str | None = None
    next_step: str | None = None
    next_step_acknowledged: bool = False
    staff_connected: bool = False
    user_connected: bool = False
    last_response: dict[str, Any] | None = None
    last_events: list[dict[str, Any]] = field(default_factory=list)
    idempotency: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_predictions: dict[str, PendingPrediction] = field(default_factory=dict)
    encounter_number: int = 1
    encounter_id: str = field(default_factory=lambda: secrets.token_urlsafe(12))

    @property
    def active_question(self) -> str | None:
        return ACTIVE_QUESTIONS.get(self.workflow_state)
