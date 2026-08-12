from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from api.domain import Purpose, RecoveryStatus, Role, Session, SignIntent, WorkflowState


class WorkflowError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TransitionResult:
    changed: bool


PURPOSE_STATES = {
    WorkflowState.PURPOSE_TREATMENT_CHECK,
    WorkflowState.PURPOSE_REFERRAL_CHECK,
    WorkflowState.PURPOSE_ADMIN_CHECK,
}


def _require_role(role: Role, expected: Role) -> None:
    if role is not expected:
        raise WorkflowError("INVALID_ROLE", f"Action requires {expected.value} role")


def apply_sign(session: Session, intent: SignIntent) -> TransitionResult:
    state = session.workflow_state
    if state not in PURPOSE_STATES:
        raise WorkflowError("INVALID_TRANSITION", "Sign responses are only valid during purpose questions")

    session.last_response = {"kind": "SIGN", "intent": intent.value}
    if intent is SignIntent.SIGN_UNKNOWN:
        session.recovery_status = RecoveryStatus.UNKNOWN
        return TransitionResult(False)
    if intent is SignIntent.SIGN_HELP:
        session.recovery_status = RecoveryStatus.HUMAN_HELP
        return TransitionResult(False)
    if intent is SignIntent.SIGN_YES:
        session.resolved_purpose = {
            WorkflowState.PURPOSE_TREATMENT_CHECK: Purpose.TREATMENT,
            WorkflowState.PURPOSE_REFERRAL_CHECK: Purpose.REFERRAL,
            WorkflowState.PURPOSE_ADMIN_CHECK: Purpose.ADMIN_DOCUMENT,
        }[state]
        session.workflow_state = WorkflowState.IDENTITY_DOCUMENT
        session.recovery_status = RecoveryStatus.NONE
        return TransitionResult(True)

    if state is WorkflowState.PURPOSE_TREATMENT_CHECK:
        session.workflow_state = WorkflowState.PURPOSE_REFERRAL_CHECK
        session.recovery_status = RecoveryStatus.NONE
        return TransitionResult(True)
    if state is WorkflowState.PURPOSE_REFERRAL_CHECK:
        session.workflow_state = WorkflowState.PURPOSE_ADMIN_CHECK
        session.recovery_status = RecoveryStatus.NONE
        return TransitionResult(True)

    session.recovery_status = RecoveryStatus.TEXT_FALLBACK
    return TransitionResult(False)


def apply_event(session: Session, role: Role, event_type: str, payload: dict[str, Any]) -> TransitionResult:
    state = session.workflow_state

    if event_type == "QUESTION_SENT_TREATMENT":
        _require_role(role, Role.STAFF)
        if state is not WorkflowState.SESSION_START:
            raise WorkflowError("INVALID_TRANSITION", "Treatment question requires SESSION_START")
        session.workflow_state = WorkflowState.PURPOSE_TREATMENT_CHECK
        return TransitionResult(True)

    if event_type == "USER_TEXT_SUBMITTED":
        _require_role(role, Role.USER)
        if state not in PURPOSE_STATES:
            raise WorkflowError("INVALID_TRANSITION", "Text fallback requires an active purpose question")
        text = str(payload.get("text", "")).strip()
        if not text:
            raise WorkflowError("INVALID_MODEL_INPUT", "Text cannot be empty")
        session.exact_text = text
        session.last_response = {"kind": "TEXT", "text": text}
        session.recovery_status = RecoveryStatus.TEXT_FALLBACK
        return TransitionResult(False)

    if event_type == "HUMAN_HELP_REQUESTED":
        _require_role(role, Role.USER)
        if state not in PURPOSE_STATES:
            raise WorkflowError("INVALID_TRANSITION", "Human help requires an active purpose question")
        session.recovery_status = RecoveryStatus.HUMAN_HELP
        session.last_response = {"kind": "HELP"}
        return TransitionResult(False)

    if event_type == "RECOVERY_RESUMED":
        if state not in PURPOSE_STATES:
            raise WorkflowError("INVALID_TRANSITION", "Recovery can only resume a purpose question")
        session.recovery_status = RecoveryStatus.NONE
        return TransitionResult(False)

    if event_type == "STAFF_MANUAL_RESPONSE_ACCEPTED":
        _require_role(role, Role.STAFF)
        if state not in PURPOSE_STATES or not session.exact_text:
            raise WorkflowError("INVALID_TRANSITION", "A submitted exact-text response is required")
        try:
            purpose = Purpose(str(payload.get("purpose")))
        except ValueError as exc:
            raise WorkflowError("INVALID_MODEL_INPUT", "A valid explicit purpose is required") from exc
        session.resolved_purpose = purpose
        session.workflow_state = WorkflowState.IDENTITY_DOCUMENT
        session.recovery_status = RecoveryStatus.NONE
        return TransitionResult(True)

    if event_type in {"IDENTITY_DOCUMENT_RECEIVED", "IDENTITY_DOCUMENT_UNAVAILABLE"}:
        _require_role(role, Role.STAFF)
        if state is not WorkflowState.IDENTITY_DOCUMENT:
            raise WorkflowError("INVALID_TRANSITION", "Identity action requires IDENTITY_DOCUMENT")
        session.workflow_state = WorkflowState.INSURANCE_DOCUMENT
        return TransitionResult(True)

    if event_type in {"INSURANCE_RECEIVED", "INSURANCE_NOT_USED"}:
        _require_role(role, Role.STAFF)
        if state is not WorkflowState.INSURANCE_DOCUMENT:
            raise WorkflowError("INVALID_TRANSITION", "Insurance action requires INSURANCE_DOCUMENT")
        session.workflow_state = WorkflowState.NEXT_STEP
        return TransitionResult(True)

    if event_type == "NEXT_STEP_SENT":
        _require_role(role, Role.STAFF)
        if state is not WorkflowState.NEXT_STEP:
            raise WorkflowError("INVALID_TRANSITION", "Next step requires NEXT_STEP")
        instruction = str(payload.get("instruction", "")).strip()
        if not instruction:
            raise WorkflowError("INVALID_MODEL_INPUT", "Instruction cannot be empty")
        session.next_step = instruction
        return TransitionResult(False)

    if event_type == "NEXT_STEP_ACKNOWLEDGED":
        _require_role(role, Role.USER)
        if state is not WorkflowState.NEXT_STEP or not session.next_step:
            raise WorkflowError("INVALID_TRANSITION", "A sent next step is required")
        session.next_step_acknowledged = True
        return TransitionResult(False)

    if event_type == "SESSION_COMPLETED":
        _require_role(role, Role.STAFF)
        if state is not WorkflowState.NEXT_STEP or not session.next_step_acknowledged:
            raise WorkflowError("INVALID_TRANSITION", "User acknowledgement is required before completion")
        session.workflow_state = WorkflowState.COMPLETE
        return TransitionResult(True)

    raise WorkflowError("INVALID_TRANSITION", f"Unsupported event: {event_type}")
