"""Black-box REST/WebSocket integration probe for a running SAMBUT backend."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from uuid import uuid4

import httpx
import websockets


BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"


async def main() -> None:
    async with httpx.AsyncClient(base_url=BASE, timeout=10) as client:
        health = (await client.get("/health")).json()
        ready = (await client.get("/ready")).json()
        created = (await client.post("/api/v1/sessions", json={})).json()
        session_id = created["session_id"]
        joined = (await client.post(f"/api/v1/sessions/{session_id}/join", json={"join_code": created["join_code"]})).json()
        headers = {"Authorization": f"Bearer {created['staff_token']}"}
        user_headers = {"Authorization": f"Bearer {joined['user_token']}"}
        ws_base = BASE.replace("http://", "ws://").replace("https://", "wss://")
        async with websockets.connect(f"{ws_base}/api/v1/sessions/{session_id}/ws?token={created['staff_token']}") as staff_ws, websockets.connect(f"{ws_base}/api/v1/sessions/{session_id}/ws?token={joined['user_token']}") as user_ws:
            await asyncio.wait_for(staff_ws.recv(), 5)
            await asyncio.wait_for(user_ws.recv(), 5)
            snapshot = (await client.get(f"/api/v1/sessions/{session_id}", headers=headers)).json()
            event_id = str(uuid4())
            event = {"event_type": "QUESTION_SENT_TREATMENT", "client_event_id": event_id, "expected_version": snapshot["version"], "payload": {}}
            valid = await client.post(f"/api/v1/sessions/{session_id}/events", headers=headers, json=event)
            duplicate = await client.post(f"/api/v1/sessions/{session_id}/events", headers=headers, json=event)
            stale = await client.post(f"/api/v1/sessions/{session_id}/events", headers=user_headers, json={"event_type":"HUMAN_HELP_REQUESTED","client_event_id":str(uuid4()),"expected_version":0,"payload":{}})
            invalid_role = await client.post(f"/api/v1/sessions/{session_id}/events", headers=user_headers, json={"event_type":"QUESTION_SENT_TREATMENT","client_event_id":str(uuid4()),"expected_version":1,"payload":{}})
            heartbeat_started = time.monotonic()
            while time.monotonic() - heartbeat_started < 61:
                await staff_ws.send("ping")
                while True:
                    pong = await asyncio.wait_for(staff_ws.recv(), 5)
                    if pong == "pong":
                        break
                await asyncio.sleep(10)
        reconnect = (await client.get(f"/api/v1/sessions/{session_id}", headers=user_headers)).json()
        unavailable = await client.post(
            f"/api/v1/sessions/{session_id}/sign/predict", headers=user_headers,
            json={"client_event_id": str(uuid4()), "expected_version": reconnect["version"], "landmarks": [[0.0] * 261 for _ in range(30)]},
        )
        after_invalid_input = (await client.get(f"/api/v1/sessions/{session_id}", headers=user_headers)).json()

        async def advance(token_headers: dict[str, str], event_type: str, version: int, payload: dict | None = None) -> dict:
            response = await client.post(
                f"/api/v1/sessions/{session_id}/events", headers=token_headers,
                json={"event_type": event_type, "client_event_id": str(uuid4()), "expected_version": version, "payload": payload or {}},
            )
            response.raise_for_status()
            return response.json()["snapshot"]

        current = reconnect
        current = await advance(user_headers, "USER_TEXT_SUBMITTED", current["version"], {"text": "rujukan"})
        current = await advance(headers, "STAFF_MANUAL_RESPONSE_ACCEPTED", current["version"], {"purpose": "REFERRAL"})
        current = await advance(headers, "IDENTITY_DOCUMENT_RECEIVED", current["version"])
        current = await advance(headers, "INSURANCE_NOT_USED", current["version"])
        current = await advance(headers, "NEXT_STEP_SENT", current["version"], {"instruction": "Silakan menunggu."})
        current = await advance(user_headers, "NEXT_STEP_ACKNOWLEDGED", current["version"])
        current = await advance(headers, "SESSION_COMPLETED", current["version"])
        first_complete = current["workflow_state"] == "COMPLETE" and current["resolved_purpose"] == "REFERRAL"
        current = await advance(headers, "NEXT_PATIENT_STARTED", current["version"])
        reset_clean = current["encounter_number"] == 2 and current["resolved_purpose"] is None and current["exact_text"] is None
        current = await advance(headers, "QUESTION_SENT_TREATMENT", current["version"])
        current = await advance(user_headers, "USER_TEXT_SUBMITTED", current["version"], {"text": "berobat"})
        current = await advance(headers, "STAFF_MANUAL_RESPONSE_ACCEPTED", current["version"], {"purpose": "TREATMENT"})
        current = await advance(headers, "IDENTITY_DOCUMENT_RECEIVED", current["version"])
        current = await advance(headers, "INSURANCE_RECEIVED", current["version"])
        current = await advance(headers, "NEXT_STEP_SENT", current["version"], {"instruction": "Silakan menunggu."})
        current = await advance(user_headers, "NEXT_STEP_ACKNOWLEDGED", current["version"])
        current = await advance(headers, "SESSION_COMPLETED", current["version"])
        second_complete = current["workflow_state"] == "COMPLETE" and current["encounter_number"] == 2
    result = {"health": health, "ready": ready, "both_roles": snapshot["staff_connected"] and snapshot["user_connected"], "valid_event": valid.status_code == 200, "duplicate_idempotent": duplicate.json().get("duplicate") is True, "stale_rejected": stale.status_code == 409, "invalid_role_rejected": invalid_role.status_code == 403, "websocket_heartbeat_seconds": round(time.monotonic() - heartbeat_started, 1), "reconnect_snapshot": reconnect["workflow_state"] == "PURPOSE_TREATMENT_CHECK", "invalid_model_input_holds": unavailable.status_code == 422 and after_invalid_input["version"] == reconnect["version"], "first_encounter_complete": first_complete, "next_patient_clean": reset_clean, "second_encounter_complete": second_complete}
    print(json.dumps(result, indent=2))
    if not all(value for key, value in result.items() if key not in {"health", "ready", "websocket_heartbeat_seconds"}):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
