param([string]$Python = ".venv-detector\Scripts\python.exe", [int]$Port = 7870)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Python)) { throw "Detector Python not found: $Python" }
$model = (Resolve-Path "$PSScriptRoot\..\artifacts\sign-new-v9-yolo11n.pt").Path
$env:SAMBUT_DETECTOR_MODEL = $model
& $Python -m uvicorn detector_service.main:app --host 127.0.0.1 --port $Port

