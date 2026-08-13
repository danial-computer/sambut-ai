param([string]$DetectorUrl = "http://127.0.0.1:7870", [string]$BackendUrl = "http://127.0.0.1:7860")
$ErrorActionPreference = "Stop"
$detector = Invoke-RestMethod "$DetectorUrl/health" -TimeoutSec 10
if ($detector.ready -ne $true) { throw "Detector is not ready" }
$health = Invoke-RestMethod "$BackendUrl/health" -TimeoutSec 10
if ($health.status -ne "ok" -or $health.model_loaded -ne $true) { throw "Backend model is not loaded" }
$ready = Invoke-RestMethod "$BackendUrl/ready" -TimeoutSec 10
if ($ready.ready -ne $true) { throw "Backend is not ready: $($ready.reason)" }
[pscustomobject]@{ detector_ready=$detector.ready; model_id=$detector.model_id; backend_status=$health.status; model_loaded=$health.model_loaded; backend_ready=$ready.ready }

