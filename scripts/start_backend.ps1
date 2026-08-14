param([string]$Python = "", [int]$Port = 7860, [string]$DetectorUrl = "http://127.0.0.1:7870")
$ErrorActionPreference = "Stop"
if (-not $Python) {
    if (Test-Path "$PSScriptRoot\..\.venv-backend\Scripts\python.exe") {
        $Python = (Resolve-Path "$PSScriptRoot\..\.venv-backend\Scripts\python.exe").Path
    } elseif (Test-Path "$PSScriptRoot\..\venv\Scripts\python.exe") {
        $Python = (Resolve-Path "$PSScriptRoot\..\venv\Scripts\python.exe").Path
    } else {
        $Python = "python"
    }
}
if (-not (Test-Path $Python)) { throw "Backend Python not found: $Python" }
$env:SAMBUT_DETECTOR_URL = $DetectorUrl
& $Python -m uvicorn api.main:app --host 127.0.0.1 --port $Port

