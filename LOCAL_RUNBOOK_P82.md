# P8.2 reproducible local stack

Use Python 3.12 for the isolated detector environment and the repository's
existing backend environment for the workflow service. Do not place any
Roboflow credential in `.env`, logs, source, or commits; runtime uses the
already-downloaded, attributed local artifact.

1. Install `requirements-detector.txt` into `.venv-detector` and
   `requirements.txt` into `.venv-backend`.
2. Start the detector on port 7870 with `SAMBUT_DETECTOR_MODEL` pointing to
   `artifacts/sign-new-v9-yolo11n.pt`.
3. Confirm `/health` returns `ready=true` and the documented SHA-256.
4. Start the workflow backend on port 7860 with
   `SAMBUT_DETECTOR_URL=http://127.0.0.1:7870`.
5. Confirm backend `/health` returns `model_loaded=true` and `/ready` returns
   `ready=true` before starting the frontend.
6. Start the frontend with
   `NEXT_PUBLIC_SAMBUT_API_URL=http://127.0.0.1:7860`.

All three processes must stay alive. Backend unit tests do not prove runtime
readiness. The held-out evaluation and end-to-end evidence are maintained in
`submission-control/P82` outside this repository.
