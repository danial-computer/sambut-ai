param([string]$Python = "", [int]$Port = 7870)
$ErrorActionPreference = "Stop"
if (-not $Python) {
    if (Test-Path "$PSScriptRoot\..\.venv-detector\Scripts\python.exe") {
        $Python = (Resolve-Path "$PSScriptRoot\..\.venv-detector\Scripts\python.exe").Path
    } elseif (Test-Path "$PSScriptRoot\..\venv\Scripts\python.exe") {
        $Python = (Resolve-Path "$PSScriptRoot\..\venv\Scripts\python.exe").Path
    } else {
        $Python = "python"
    }
}
if (-not (Test-Path $Python)) { throw "Detector Python not found: $Python" }
$model = (Resolve-Path "$PSScriptRoot\..\artifacts\sign-new-v9-yolo11n.pt").Path
$env:SAMBUT_DETECTOR_MODEL = $model
& $Python -m uvicorn detector_service.main:app --host 127.0.0.1 --port $Port

