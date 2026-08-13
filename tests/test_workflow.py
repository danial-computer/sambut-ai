from datetime import UTC, datetime, timedelta

import pytest

from api.domain import RecoveryStatus, Role, Session, SignIntent, WorkflowState
from api.sessions import SessionService, SessionServiceError
from api.workflow import WorkflowError, apply_event, apply_sign


def make_session(state=WorkflowState.PURPOSE_TREATMENT_CHECK):
    now = datetime.now(UTC)
    return Session("session", "staff", "user", "JOINCODE", state, now, now, now + timedelta(minutes=5))


@pytest.mark.parametrize(
    "state,intent,next_state,purpose",
    [
        (WorkflowState.PURPOSE_TREATMENT_CHECK, SignIntent.SIGN_YES, WorkflowState.IDENTITY_DOCUMENT, "TREATMENT"),
        (WorkflowState.PURPOSE_TREATMENT_CHECK, SignIntent.SIGN_NO, WorkflowState.PURPOSE_REFERRAL_CHECK, None),
        (WorkflowState.PURPOSE_REFERRAL_CHECK, SignIntent.SIGN_YES, WorkflowState.IDENTITY_DOCUMENT, "REFERRAL"),
        (WorkflowState.PURPOSE_REFERRAL_CHECK, SignIntent.SIGN_NO, WorkflowState.PURPOSE_ADMIN_CHECK, None),
        (WorkflowState.PURPOSE_ADMIN_CHECK, SignIntent.SIGN_YES, WorkflowState.IDENTITY_DOCUMENT, "ADMIN_DOCUMENT"),
    ],
)
def test_valid_sign_transitions(state, intent, next_state, purpose):
    session = make_session(state)
    apply_sign(session, intent)
    assert session.workflow_state is next_state
    assert (session.resolved_purpose.value if session.resolved_purpose else None) == purpose


def test_third_no_does_not_default_admin():
    session = make_session(WorkflowState.PURPOSE_ADMIN_CHECK)
    result = apply_sign(session, SignIntent.SIGN_NO)
    assert result.changed is False
    assert session.workflow_state is WorkflowState.PURPOSE_ADMIN_CHECK
    assert session.resolved_purpose is None
    assert session.recovery_status is RecoveryStatus.TEXT_FALLBACK


def test_unknown_never_advances():
    session = make_session()
    result = apply_sign(session, SignIntent.SIGN_UNKNOWN)
    assert result.changed is False
    assert session.workflow_state is WorkflowState.PURPOSE_TREATMENT_CHECK
    assert session.recovery_status is RecoveryStatus.UNKNOWN


def test_help_never_resolves_purpose():
    session = make_session()
    result = apply_sign(session, SignIntent.SIGN_HELP)
    assert result.changed is False
    assert session.resolved_purpose is None
    assert session.recovery_status is RecoveryStatus.HUMAN_HELP


def test_sign_rejected_outside_purpose_states():
    with pytest.raises(WorkflowError):
        apply_sign(make_session(WorkflowState.IDENTITY_DOCUMENT), SignIntent.SIGN_YES)


@pytest.mark.parametrize("event_type", ["IDENTITY_DOCUMENT_RECEIVED", "IDENTITY_DOCUMENT_UNAVAILABLE"])
def test_identity_physical_actions(event_type):
    session = make_session(WorkflowState.IDENTITY_DOCUMENT)
    apply_event(session, Role.STAFF, event_type, {})
    assert session.workflow_state is WorkflowState.INSURANCE_DOCUMENT


@pytest.mark.parametrize("event_type", ["INSURANCE_RECEIVED", "INSURANCE_NOT_USED"])
def test_insurance_physical_actions(event_type):
    session = make_session(WorkflowState.INSURANCE_DOCUMENT)
    apply_event(session, Role.STAFF, event_type, {})
    assert session.workflow_state is WorkflowState.NEXT_STEP


def test_user_cannot_advance_physical_document():
    with pytest.raises(WorkflowError) as error:
        apply_event(make_session(WorkflowState.IDENTITY_DOCUMENT), Role.USER, "IDENTITY_DOCUMENT_RECEIVED", {})
    assert error.value.code == "INVALID_ROLE"


def test_complete_requires_instruction_and_acknowledgement():
    session = make_session(WorkflowState.NEXT_STEP)
    with pytest.raises(WorkflowError):
        apply_event(session, Role.STAFF, "SESSION_COMPLETED", {})
    apply_event(session, Role.STAFF, "NEXT_STEP_SENT", {"instruction": "Tunggu di Poli Umum"})
    apply_event(session, Role.USER, "NEXT_STEP_ACKNOWLEDGED", {})
    apply_event(session, Role.STAFF, "SESSION_COMPLETED", {})
    assert session.workflow_state is WorkflowState.COMPLETE


def test_expired_session_is_not_reused():
    service = SessionService(ttl_seconds=-1)
    session = service.create()
    with pytest.raises(SessionServiceError) as error:
        service.authenticate(session.session_id, session.staff_token)
    assert error.value.code == "SESSION_EXPIRED"


def test_fixture_referral_sign_path_uses_production_transition_engine():
    service = SessionService()
    session = service.create()
    service.apply_event(
        session.session_id,
        session.staff_token,
        "QUESTION_SENT_TREATMENT",
        "fixture-question",
        0,
        {},
    )
    first_prediction = service.save_prediction(session, SignIntent.SIGN_NO, 0.91, 12)
    first_snapshot, accepted, _ = service.confirm_prediction(
        session.session_id,
        session.user_token,
        first_prediction,
        "fixture-no",
        1,
    )
    assert accepted is SignIntent.SIGN_NO
    assert first_snapshot.workflow_state is WorkflowState.PURPOSE_REFERRAL_CHECK

    second_prediction = service.save_prediction(session, SignIntent.SIGN_YES, 0.94, 11)
    second_snapshot, accepted, _ = service.confirm_prediction(
        session.session_id,
        session.user_token,
        second_prediction,
        "fixture-yes",
        2,
    )
    assert accepted is SignIntent.SIGN_YES
    assert second_snapshot.workflow_state is WorkflowState.IDENTITY_DOCUMENT
    assert second_snapshot.resolved_purpose.value == "REFERRAL"


def test_unknown_fixture_holds_exact_state_and_version_only_records_recovery():
    service = SessionService()
    session = service.create()
    service.apply_event(session.session_id, session.staff_token, "QUESTION_SENT_TREATMENT", "question-unknown", 0, {})
    snapshot = service.record_unknown(session)
    assert snapshot.workflow_state is WorkflowState.PURPOSE_TREATMENT_CHECK
    assert snapshot.recovery_status is RecoveryStatus.UNKNOWN


def test_next_patient_is_staff_only_and_clears_encounter_state():
    service = SessionService()
    session = service.create()
    session.workflow_state = WorkflowState.COMPLETE
    session.resolved_purpose = "REFERRAL"
    session.recovery_status = RecoveryStatus.TEXT_FALLBACK
    session.exact_text = "data pasien A"
    session.next_step = "instruksi A"
    session.next_step_acknowledged = True
    session.last_response = {"kind": "TEXT"}
    old_encounter = session.encounter_id
    with pytest.raises(SessionServiceError) as error:
        service.apply_event(session.session_id, session.user_token, "NEXT_PATIENT_STARTED", "next-user", 0, {})
    assert error.value.code == "INVALID_ROLE"
    snapshot, duplicate = service.apply_event(
        session.session_id, session.staff_token, "NEXT_PATIENT_STARTED", "next-staff", 0, {}
    )
    assert duplicate is False
    assert snapshot.workflow_state is WorkflowState.SESSION_START
    assert snapshot.encounter_number == 2
    assert snapshot.encounter_id != old_encounter
    assert snapshot.resolved_purpose is None
    assert snapshot.exact_text is None
    assert snapshot.next_step is None
    assert snapshot.next_step_acknowledged is False
    assert snapshot.last_response is None
