from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as value:
        yield value


@pytest.fixture
def session(client):
    created = client.post("/api/v1/sessions").json()
    joined = client.post(
        f"/api/v1/sessions/{created['session_id']}/join",
        json={"join_code": created["join_code"]},
    ).json()
    return {**created, **joined}


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def event(client, session, token, event_type, version, payload=None, event_id=None):
    return client.post(
        f"/api/v1/sessions/{session['session_id']}/events",
        headers=auth(token),
        json={
            "event_type": event_type,
            "client_event_id": event_id or str(uuid4()),
            "expected_version": version,
            "payload": payload or {},
        },
    )


def test_health_is_truthful(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is False
    assert body["model_version"] is None
    assert body["supported_intents"] == ["SIGN_YES", "SIGN_NO", "SIGN_HELP", "SIGN_UNKNOWN"]


def test_ready_is_false_without_artifact(client):
    body = client.get("/ready").json()
    assert body["ready"] is False
    assert body["reason"] == "MODEL_NOT_CONFIGURED"


def test_missing_model_is_deterministically_unavailable(client):
    payload = {"session_id": "same", "landmarks": [[0.0] * 261 for _ in range(30)]}
    results = [client.post("/api/v1/sign/predict", json=payload).json() for _ in range(20)]
    assert {item["status"] for item in results} == {"MODEL_UNAVAILABLE"}
    assert all(item["intent"] is None and item["confidence"] is None for item in results)


def test_create_session_uses_opaque_credentials(client):
    body = client.post("/api/v1/sessions").json()
    assert len(body["session_id"]) >= 16
    assert len(body["staff_token"]) >= 32
    assert len(body["join_code"]) == 8
    assert body["snapshot"]["workflow_state"] == "SESSION_START"


def test_local_demo_bootstrap_is_one_use_and_staff_scoped(client, monkeypatch):
    import api.main as main_module
    monkeypatch.setattr(main_module, "LOCAL_DEMO", True)
    created = client.post("/api/v1/sessions").json()
    response = client.post("/api/v1/local-demo/bootstrap", json={
        "session_id": created["session_id"], "staff_token": created["staff_token"],
    })
    assert response.status_code == 200
    nonce = response.json()["nonce"]
    first = client.get(f"/api/v1/local-demo/bootstrap/{nonce}")
    assert first.status_code == 200
    assert first.json() == {
        "role": "STAFF", "sessionId": created["session_id"],
        "token": created["staff_token"], "joinCode": created["join_code"],
    }
    assert client.get(f"/api/v1/local-demo/bootstrap/{nonce}").status_code == 404


def test_join_rejects_wrong_code(client):
    created = client.post("/api/v1/sessions").json()
    response = client.post(f"/api/v1/sessions/{created['session_id']}/join", json={"join_code": "WRONG00"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "INVALID_ROLE"


def test_join_and_get_snapshot(session, client):
    response = client.get(
        f"/api/v1/sessions/{session['session_id']}", headers=auth(session["user_token"])
    )
    assert response.status_code == 200
    assert response.json()["workflow_state"] == "SESSION_START"


def test_get_rejects_missing_token(session, client):
    response = client.get(f"/api/v1/sessions/{session['session_id']}")
    assert response.status_code == 403


def test_staff_starts_treatment_question(session, client):
    response = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0)
    assert response.status_code == 200
    assert response.json()["snapshot"]["workflow_state"] == "PURPOSE_TREATMENT_CHECK"


def test_user_cannot_start_treatment_question(session, client):
    response = event(client, session, session["user_token"], "QUESTION_SENT_TREATMENT", 0)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "INVALID_ROLE"


def test_duplicate_event_is_idempotent(session, client):
    event_id = str(uuid4())
    first = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0, event_id=event_id)
    second = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0, event_id=event_id)
    assert first.json()["snapshot"]["version"] == 1
    assert second.json()["snapshot"]["version"] == 1
    assert second.json()["duplicate"] is True


def test_stale_event_returns_current_snapshot(session, client):
    event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0)
    response = event(client, session, session["user_token"], "HUMAN_HELP_REQUESTED", 0)
    assert response.status_code == 409
    assert response.json()["detail"]["snapshot"]["version"] == 1


def test_text_fallback_reaches_staff_snapshot(session, client):
    started = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0).json()
    response = event(
        client,
        session,
        session["user_token"],
        "USER_TEXT_SUBMITTED",
        started["snapshot"]["version"],
        {"text": "Saya ingin mengurus rujukan"},
    )
    assert response.json()["snapshot"]["exact_text"] == "Saya ingin mengurus rujukan"
    assert response.json()["snapshot"]["workflow_state"] == "PURPOSE_TREATMENT_CHECK"


def test_text_is_length_limited(session, client):
    started = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0).json()
    response = event(
        client, session, session["user_token"], "USER_TEXT_SUBMITTED", started["snapshot"]["version"], {"text": "x" * 501}
    )
    assert response.status_code == 422


def test_session_prediction_is_unavailable_and_holds_state(session, client):
    started = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0).json()
    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/sign/predict",
        headers=auth(session["user_token"]),
        json={
            "client_event_id": str(uuid4()),
            "expected_version": started["snapshot"]["version"],
            "landmarks": [[0.0] * 261 for _ in range(30)],
        },
    )
    assert response.json()["status"] == "MODEL_UNAVAILABLE"
    current = client.get(
        f"/api/v1/sessions/{session['session_id']}", headers=auth(session["staff_token"])
    ).json()
    assert current["workflow_state"] == "PURPOSE_TREATMENT_CHECK"
    assert current["version"] == 1


def test_prediction_requires_exactly_one_input(session, client):
    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/sign/predict",
        headers=auth(session["user_token"]),
        json={"client_event_id": str(uuid4()), "expected_version": 0},
    )
    assert response.status_code == 422


def test_user_websocket_receives_authoritative_snapshot(session, client):
    url = f"/api/v1/sessions/{session['session_id']}/ws?token={session['user_token']}"
    with client.websocket_connect(url) as websocket:
        message = websocket.receive_json()
        assert message["type"] == "SNAPSHOT"
        assert message["snapshot"]["user_connected"] is True


def test_websocket_rejects_bad_token(session, client):
    with pytest.raises(Exception):
        with client.websocket_connect(f"/api/v1/sessions/{session['session_id']}/ws?token=bad"):
            pass


def test_cors_allows_locked_local_origin(client):
    response = client.options(
        "/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_does_not_reflect_unknown_origin(client):
    response = client.options(
        "/health",
        headers={"Origin": "https://attacker.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in response.headers


def test_full_manual_recovery_to_complete(session, client):
    version = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0).json()["snapshot"]["version"]
    version = event(client, session, session["user_token"], "USER_TEXT_SUBMITTED", version, {"text": "rujukan"}).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "STAFF_MANUAL_RESPONSE_ACCEPTED", version, {"purpose": "REFERRAL"}).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "IDENTITY_DOCUMENT_RECEIVED", version).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "INSURANCE_NOT_USED", version).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "NEXT_STEP_SENT", version, {"instruction": "Silakan menunggu di Ruang Tunggu Poli Umum."}).json()["snapshot"]["version"]
    version = event(client, session, session["user_token"], "NEXT_STEP_ACKNOWLEDGED", version).json()["snapshot"]["version"]
    completed = event(client, session, session["staff_token"], "SESSION_COMPLETED", version).json()["snapshot"]
    assert completed["workflow_state"] == "COMPLETE"
    assert completed["resolved_purpose"] == "REFERRAL"


def test_two_consecutive_encounters_keep_pairing_and_prevent_leakage(session, client):
    version = event(client, session, session["staff_token"], "QUESTION_SENT_TREATMENT", 0).json()["snapshot"]["version"]
    version = event(client, session, session["user_token"], "USER_TEXT_SUBMITTED", version, {"text": "rujukan pasien A"}).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "STAFF_MANUAL_RESPONSE_ACCEPTED", version, {"purpose": "REFERRAL"}).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "IDENTITY_DOCUMENT_RECEIVED", version).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "INSURANCE_NOT_USED", version).json()["snapshot"]["version"]
    version = event(client, session, session["staff_token"], "NEXT_STEP_SENT", version, {"instruction": "instruksi pasien A"}).json()["snapshot"]["version"]
    version = event(client, session, session["user_token"], "NEXT_STEP_ACKNOWLEDGED", version).json()["snapshot"]["version"]
    completed = event(client, session, session["staff_token"], "SESSION_COMPLETED", version).json()["snapshot"]
    reset = event(client, session, session["staff_token"], "NEXT_PATIENT_STARTED", completed["version"]).json()["snapshot"]
    assert reset["workflow_state"] == "SESSION_START"
    assert reset["encounter_number"] == 2
    assert reset["resolved_purpose"] is None
    assert reset["exact_text"] is None
    assert reset["next_step"] is None
    assert reset["last_response"] is None
    assert client.get(f"/api/v1/sessions/{session['session_id']}", headers=auth(session["user_token"])).json()["encounter_id"] == reset["encounter_id"]
