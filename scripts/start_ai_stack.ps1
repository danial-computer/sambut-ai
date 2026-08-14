param([string]$DetectorPython = "", [string]$BackendPython = "")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$defPython = if (Test-Path "$repo\venv\Scripts\python.exe") { "$repo\venv\Scripts\python.exe" } else { "python" }
if (-not $DetectorPython) { $DetectorPython = if (Test-Path "$repo\.venv-detector\Scripts\python.exe") { "$repo\.venv-detector\Scripts\python.exe" } else { $defPython } }
if (-not $BackendPython) { $BackendPython = if (Test-Path "$repo\.venv-backend\Scripts\python.exe") { "$repo\.venv-backend\Scripts\python.exe" } else { $defPython } }
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\start_detector.ps1", "-Python", "`"$DetectorPython`"" -WorkingDirectory $repo
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\start_backend.ps1", "-Python", "`"$BackendPython`"" -WorkingDirectory $repo
Write-Host "Detector and backend started in visible terminals. Run scripts\check_stack.ps1 before the frontend."

