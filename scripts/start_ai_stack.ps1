param([string]$DetectorPython = ".venv-detector\Scripts\python.exe", [string]$BackendPython = ".venv-backend\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..").Path
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\start_detector.ps1", "-Python", $DetectorPython -WorkingDirectory $repo
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\start_backend.ps1", "-Python", $BackendPython -WorkingDirectory $repo
Write-Host "Detector and backend started in visible terminals. Run scripts\check_stack.ps1 before the frontend."

