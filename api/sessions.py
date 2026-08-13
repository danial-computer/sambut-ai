from __future__ import annotations

import secrets
import string
from datetime import UTC, datetime, timedelta
from threading import RLock
from typing import Any

from api.domain import PendingPrediction, RecoveryStatus, Role, Session, SignIntent, WorkflowState
from api.schemas import SessionSnapshot
from api.workflow import WorkflowError, apply_event, apply_sign
from config import MAX_TEXT_LENGTH, SESSION_TTL_SECONDS


class SessionServiceError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400, snapshot: SessionSnapshot | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.snapshot = snapshot


class SessionService:
    """Single-instance R0 store. Process restart intentionally expires all sessions."""

    def __init__(self, ttl_seconds: int = SESSION_TTL_SECONDS):
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = RLock()

    @staticmethod
    def snapshot(session: Session) -> SessionSnapshot:
        return SessionSnapshot(
            session_id=session.session_id,
            encounter_id=session.encounter_id,
            encounter_number=session.encounter_number,
            version=session.version,
            workflow_state=session.workflow_state,
            resolved_purpose=session.resolved_purpose,
            active_question=session.active_question,
            recovery_status=session.recovery_status,
            exact_text=session.exact_text,
            next_step=session.next_step,
            next_step_acknowledged=session.next_step_acknowledged,
            staff_connected=session.staff_connected,
            user_connected=session.user_connected,
            last_response=session.last_response,
            created_at=session.created_at,
            updated_at=session.updated_at,
            expires_at=session.expires_at,
        )

    def create(self) -> Session:
        now = datetime.now(UTC)
        alphabet = string.ascii_uppercase + string.digits
        with self._lock:
            while True:
                session_id = secrets.token_urlsafe(12)
                if session_id not in self._sessions:
                    break
            join_code = "".join(secrets.choice(alphabet) for _ in range(8))
            session = Session(
                session_id=session_id,
                staff_token=secrets.token_urlsafe(32),
                user_token=secrets.token_urlsafe(32),
                join_code=join_code,
                workflow_state=WorkflowState.SESSION_START,
                created_at=now,
                updated_at=now,
                expires_at=now + timedelta(seconds=self.ttl_seconds),
            )
            self._sessions[session_id] = session
            return session

    def _active(self, session_id: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionServiceError("SESSION_NOT_FOUND", "Session was not found", 404)
        if session.expires_at <= datetime.now(UTC):
            self._sessions.pop(session_id, None)
            raise SessionServiceError("SESSION_EXPIRED", "Session has expired", 410)
        return session

    def join(self, session_id: str, join_code: str) -> Session:
        with self._lock:
            session = self._active(session_id)
            if not secrets.compare_digest(session.join_code, join_code.upper()):
                raise SessionServiceError("INVALID_ROLE", "Join code is invalid", 403)
            return session

    def authenticate(self, session_id: str, token: str) -> tuple[Session, Role]:
        with self._lock:
            session = self._active(session_id)
            if secrets.compare_digest(session.staff_token, token):
                return session, Role.STAFF
            if secrets.compare_digest(session.user_token, token):
                return session, Role.USER
            raise SessionServiceError("INVALID_ROLE", "Token is invalid for this session", 403)

    def set_presence(self, session_id: str, token: str, connected: bool) -> SessionSnapshot:
        with self._lock:
            session, role = self.authenticate(session_id, token)
            if role is Role.STAFF:
                session.staff_connected = connected
            else:
                session.user_connected = connected
            session.updated_at = datetime.now(UTC)
            return self.snapshot(session)

    def _check_version(self, session: Session, expected_version: int) -> None:
        if session.version != expected_version:
            raise SessionServiceError(
                "INVALID_TRANSITION",
                "Client state is stale",
                409,
                self.snapshot(session),
            )

    def apply_event(
        self,
        session_id: str,
        token: str,
        event_type: str,
        client_event_id: str,
        expected_version: int,
        payload: dict[str, Any],
    ) -> tuple[SessionSnapshot, bool]:
        with self._lock:
            session, role = self.authenticate(session_id, token)
            if client_event_id in session.idempotency:
                return SessionSnapshot.model_validate(session.idempotency[client_event_id]), True
            self._check_version(session, expected_version)
            if event_type == "USER_TEXT_SUBMITTED":
                text = str(payload.get("text", ""))
                if len(text) > MAX_TEXT_LENGTH:
                    raise SessionServiceError("INVALID_MODEL_INPUT", "Text is too long", 422)
            if event_type == "NEXT_STEP_SENT":
                instruction = str(payload.get("instruction", ""))
                if len(instruction) > MAX_TEXT_LENGTH:
                    raise SessionServiceError("INVALID_MODEL_INPUT", "Instruction is too long", 422)
            if event_type == "NEXT_PATIENT_STARTED":
                if role is not Role.STAFF:
                    raise SessionServiceError("INVALID_ROLE", "Only staff can start the next patient", 403)
                if session.workflow_state is not WorkflowState.COMPLETE:
                    raise SessionServiceError("INVALID_TRANSITION", "Next patient requires COMPLETE", 409, self.snapshot(session))
                session.encounter_number += 1
                session.encounter_id = secrets.token_urlsafe(12)
                session.workflow_state = WorkflowState.SESSION_START
                session.resolved_purpose = None
                session.recovery_status = RecoveryStatus.NONE
                session.exact_text = None
                session.next_step = None
                session.next_step_acknowledged = False
                session.last_response = None
                session.pending_predictions.clear()
                session.last_events.clear()
                session.idempotency.clear()
                session.version += 1
                session.updated_at = datetime.now(UTC)
                result = self.snapshot(session)
                session.idempotency[client_event_id] = result.model_dump(mode="json")
                return result, False
            try:
                apply_event(session, role, event_type, payload)
            except WorkflowError as exc:
                status = 403 if exc.code == "INVALID_ROLE" else 409 if exc.code == "INVALID_TRANSITION" else 422
                raise SessionServiceError(exc.code, exc.message, status, self.snapshot(session)) from exc
            session.version += 1
            session.updated_at = datetime.now(UTC)
            session.last_events.append({"version": session.version, "event_type": event_type, "role": role.value})
            session.last_events = session.last_events[-50:]
            result = self.snapshot(session)
            session.idempotency[client_event_id] = result.model_dump(mode="json")
            if len(session.idempotency) > 100:
                session.idempotency.pop(next(iter(session.idempotency)))
            return result, False

    def record_unknown(self, session: Session) -> SessionSnapshot:
        with self._lock:
            session.recovery_status = RecoveryStatus.UNKNOWN
            session.last_response = {"kind": "SIGN", "intent": SignIntent.SIGN_UNKNOWN.value}
            session.version += 1
            session.updated_at = datetime.now(UTC)
            return self.snapshot(session)

    def save_prediction(
        self,
        session: Session,
        intent: SignIntent,
        confidence: float,
        latency_ms: int,
    ) -> str:
        with self._lock:
            prediction_id = secrets.token_urlsafe(24)
            session.pending_predictions[prediction_id] = PendingPrediction(
                prediction_id=prediction_id,
                state=session.workflow_state,
                intent=intent,
                confidence=confidence,
                latency_ms=latency_ms,
            )
            session.pending_predictions = dict(list(session.pending_predictions.items())[-10:])
            return prediction_id

    def confirm_prediction(
        self,
        session_id: str,
        token: str,
        prediction_id: str,
        client_event_id: str,
        expected_version: int,
    ) -> tuple[SessionSnapshot, SignIntent, bool]:
        with self._lock:
            session, role = self.authenticate(session_id, token)
            if role is not Role.USER:
                raise SessionServiceError("INVALID_ROLE", "Only the user can confirm a sign", 403)
            if client_event_id in session.idempotency:
                stored = session.idempotency[client_event_id]
                intent = SignIntent(stored["last_response"]["intent"])
                return SessionSnapshot.model_validate(stored), intent, True
            self._check_version(session, expected_version)
            pending = session.pending_predictions.pop(prediction_id, None)
            if pending is None or pending.state is not session.workflow_state:
                raise SessionServiceError("INVALID_TRANSITION", "Prediction is missing or stale", 409, self.snapshot(session))
            try:
                apply_sign(session, pending.intent)
            except WorkflowError as exc:
                raise SessionServiceError(exc.code, exc.message, 409, self.snapshot(session)) from exc
            session.version += 1
            session.updated_at = datetime.now(UTC)
            session.last_events.append(
                {"version": session.version, "event_type": "USER_RESPONSE_CONFIRMED", "role": role.value}
            )
            session.last_events = session.last_events[-50:]
            result = self.snapshot(session)
            session.idempotency[client_event_id] = result.model_dump(mode="json")
            return result, pending.intent, False
