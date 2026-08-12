# SAMBUT R0 backend and AI adapter

This FastAPI service is the authoritative, single-instance R0 workflow service for the P7B competition demo. It creates and joins sessions, validates role-scoped transitions, enforces version/idempotency/TTL rules, broadcasts snapshots over WebSocket, and invokes sign recognition without letting the model decide workflow state.

## Run

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 7860
```

Health: `http://127.0.0.1:7860/health`

Tests:

```powershell
.venv\Scripts\python -m pytest -q
```

Copy `.env.example` values into the deployment environment. CORS must list exact frontend origins.

## Model bundle gate

No checkpoint is included. Without a legitimate R0 bundle, `/health` reports `model_loaded=false` and every prediction returns `MODEL_UNAVAILABLE`; semantic workflow state does not advance.

A bundle is loaded only when `SAMBUT_MODEL_PATH` names a real Keras artifact accompanied by `model_metadata.json` that locks:

- class order `SIGN_YES`, `SIGN_NO`, `SIGN_HELP`;
- feature specification `mediapipe-holistic-261-v1` with 30x261 input;
- a validation-derived confidence threshold;
- model version and exact SHA-256;
- optional scaler filename when training used one.

The R0 `SIGN_UNKNOWN` behavior is threshold rejection, not a fabricated supervised class. Legacy five-class speech/sign behavior is not mounted in the production API.

## Scope and persistence

Sessions live in process memory for the single-instance preliminary demo and expire after the configured TTL. A process restart clears them. Tokens and IDs are opaque; raw video, KTP/KK data, NIK, BPJS numbers, and clinical history are not stored. Browser frames are processed only when a valid model is ready and are not persisted.
