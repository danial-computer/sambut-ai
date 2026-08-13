# SAMBUT R0 workflow backend and public-data detector

This FastAPI service is the authoritative, single-instance R0 workflow service for the P7B competition demo. It creates and joins sessions, validates role-scoped transitions, enforces version/idempotency/TTL rules, broadcasts snapshots over WebSocket, and invokes sign recognition without letting the model decide workflow state.

## P8.2 local run (three processes)

```powershell
python -m venv .venv-backend
.venv-backend\Scripts\python -m pip install -r requirements-backend-r0.txt
python -m venv .venv-detector
.venv-detector\Scripts\python -m pip install -r requirements-detector.txt

$env:SAMBUT_DETECTOR_MODEL="$PWD\artifacts\sign-new-v9-yolo11n.pt"
.venv-detector\Scripts\python -m uvicorn detector_service.main:app --host 127.0.0.1 --port 7870

$env:SAMBUT_DETECTOR_URL="http://127.0.0.1:7870"
.venv-backend\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 7860
```

Detector health: `http://127.0.0.1:7870/health`. Backend health and readiness:
`http://127.0.0.1:7860/health` and `http://127.0.0.1:7860/ready`.

Tests:

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\runtime_probe.py
```

Copy `.env.example` values into the deployment environment. CORS must list exact frontend origins.

## Active public-data detector

The checked-in P8.2 artifact is a locally trained YOLO11n detector derived from
Roboflow Universe `cappstone-bismillah/sign_new`, dataset version 9 (CC BY 4.0).
Only `Iya`, `Tidak`, and `Tolong` are mapped to the three workflow intents; every
other dataset class is non-target evidence and must resolve to `SIGN_UNKNOWN`.
This is public-dataset-grounded evidence, not qualified BISINDO validation and
not a claim of general sign-language translation. See `artifacts/SIGN_NEW_LICENSE.md`.

The detector accepts exactly 30 real JPEG frames. It requires at least three
target-bearing frames and a 0.70 dominant share after a validation/OOD-selected
0.50 confidence threshold. Ambiguous, malformed, conflicting, and non-target
input fails closed. The workflow backend remains the sole state authority.

## Legacy Keras bundle gate

The older landmark adapter remains only for compatibility. Without either a
valid detector service or strict Keras bundle, `/health` reports
`model_loaded=false` and prediction fails closed.

A bundle is loaded only when `SAMBUT_MODEL_PATH` names a real Keras artifact accompanied by `model_metadata.json` that locks:

- class order `SIGN_YES`, `SIGN_NO`, `SIGN_HELP`;
- feature specification `mediapipe-holistic-261-v1` with 30x261 input;
- a validation-derived confidence threshold;
- model version and exact SHA-256;
- optional scaler filename when training used one.

The R0 `SIGN_UNKNOWN` behavior is threshold rejection, not a fabricated supervised class. Legacy five-class speech/sign behavior is not mounted in the production API.

## Future human-data research path (not the active P8.3 runtime)

The following collector/Keras pipeline is retained for a future independently
validated human-video research track. It is not required to start or reproduce
the active public-data YOLO detector, and its outputs must not be substituted
for the checked-in P8.3 artifact without repeating the evidence gates.

1. Copy `examples/sign_definitions.example.json` outside the repository and
   fill every reference, validator, region, form, and permission field without
   inventing a sign.
2. Collect consented human recordings, one explicit class and signer at a time:

```powershell
python -m data_collector.collector --class SIGN_YES --signer-id signer01 `
  --consent-confirmed --consent-reference consent-001 `
  --sign-definitions C:\path\sign_definitions.json `
  --sign-definition-id r0-yes-v1 --region Banten --output-dir C:\path\dataset `
  --samples 10 --duration 2.5 --retain-raw
```

3. Collect a separate OOD manifest using real, consented neutral/no-sign,
   incomplete-motion, and ordinary unrelated hand-movement inputs. OOD samples
   are rejection evidence, not linguistic labels. Use
   `python -m data_collector.ood_collector --help` for the consent-gated tool.
4. Run the only prepare→train→evaluate→package command:

```powershell
python -m training.run_pipeline --dataset-root C:\path\dataset `
  --manifest C:\path\dataset\dataset_manifest.csv `
  --sign-definitions C:\path\sign_definitions.json `
  --ood-manifest C:\path\dataset\ood_manifest.csv `
  --output-dir C:\path\bundle --model-version r0-YYYYMMDD.1 `
  --target-region Banten
```

The command refuses synthetic/kinematic provenance, invalid 30×261 samples,
missing consent traces, incomplete class/split coverage, source/augmentation
leakage, and incomplete OOD coverage. It splits originals before any optional
augmentation, fits the scaler on training data only, selects UNKNOWN threshold
from validation plus OOD evidence, writes the exact `.keras` bundle contract,
and records deterministic held-out evaluation. Horizontal mirroring is disabled
because semantic preservation has not been established for the R0 vocabulary.

Everything under `legacy/unsafe_experiments/` is audit-only and forbidden for
production training or evidence.

Before validation, the collector can be checked without labels or saved files:

```powershell
python -m data_collector.collector_qa --auto-accept-and-discard --no-preview
```

The software-only bundle plumbing check is also non-linguistic and cannot load
in production:

```powershell
python -m training.dry_run --output-dir C:\path\test-only-bundle
```

Production metadata must declare `artifact_purpose=PRODUCTION`, regional
variant, validation-evidence reference, exact input/class/feature contracts,
data fingerprint, model hash, evaluation protocol, and every required bundle
file. The loader rejects `TEST_ONLY`, missing evidence, incompatible schema,
missing files, and hash mismatches before serving predictions.

## Scope and persistence

Sessions live in process memory for the single-instance preliminary demo and expire after the configured TTL. A process restart clears them. Tokens and IDs are opaque; raw video, KTP/KK data, NIK, BPJS numbers, and clinical history are not stored. Browser frames are processed only when a valid model is ready and are not persisted.
