# SAMBUT R0 API contract

The production service exposes server-authoritative session endpoints under `/api/v1/sessions`, a WebSocket snapshot stream at `/api/v1/sessions/{session_id}/ws`, and a fail-closed compatibility inference endpoint at `/api/v1/sign/predict`.

Recognized classes are `SIGN_YES`, `SIGN_NO`, and `SIGN_HELP`; `SIGN_UNKNOWN` is the rejection result. A model bundle is accepted only when its metadata locks that order, the `mediapipe-holistic-261-v1` input specification, a validation-derived threshold, and the exact model SHA-256.

Without a valid bundle, prediction returns `MODEL_UNAVAILABLE` with null intent, confidence, and latency. It never produces a semantic success.

Workflow state advances only through authenticated, versioned, idempotent session actions. Sign prediction does not advance state until the user submits `/sign/confirm`.
