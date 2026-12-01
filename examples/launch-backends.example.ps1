<#
.SYNOPSIS
    Example helper script to launch/stop external GPT-SoVITS and Applio RVC API services
    for ObliviousMic-OmniVoice (connection_mode = "auto" or "external_only").
.NOTES
    Copy this file and edit the placeholder paths below to match your local installation.
#>
param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [string]$GptSovitsDir = "C:\Path\To\GPT-SoVITS",
    [int]$GptSovitsPort = 9880,
    [string]$ApplioDir = "C:\Path\To\Applio",
    [int]$ApplioPort = 9890,
    [string]$OmniVoiceWorker = "C:\Path\To\package\workers\applio_vc_worker.py",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"

function Test-HttpOk([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
        return ($resp.StatusCode -lt 500)
    } catch {
        return $false
    }
}

if ($Action -eq "status") {
    $gsvOk = Test-HttpOk "http://127.0.0.1:$GptSovitsPort/openapi.json"
    $rvcOk = Test-HttpOk "http://127.0.0.1:$ApplioPort/health"
    Write-Host "GPT-SoVITS (:$GptSovitsPort) online: $gsvOk"
    Write-Host "Applio RVC (:$ApplioPort) online: $rvcOk"
    exit 0
}

if ($Action -eq "stop") {
    try { Invoke-WebRequest -Uri "http://127.0.0.1:$GptSovitsPort/control?command=exit" -TimeoutSec 2 -UseBasicParsing | Out-Null } catch {}
    try { Invoke-WebRequest -Method POST -Uri "http://127.0.0.1:$ApplioPort/shutdown" -TimeoutSec 2 -UseBasicParsing | Out-Null } catch {}
    Write-Host "Sent graceful shutdown requests to external backends."
    exit 0
}

# Start GPT-SoVITS api_v2.py if directory exists and port is not yet up
if ((Test-Path (Join-Path $GptSovitsDir "api_v2.py")) -and -not (Test-HttpOk "http://127.0.0.1:$GptSovitsPort/openapi.json")) {
    $gsvPy = Join-Path $GptSovitsDir "runtime\python.exe"
    if (-not (Test-Path $gsvPy)) { $gsvPy = "python" }
    $env:PATH = (Join-Path $GptSovitsDir "runtime") + ";" + $env:PATH
    Start-Process -FilePath $gsvPy -ArgumentList @("-I", "api_v2.py", "-a", "127.0.0.1", "-p", "$GptSovitsPort") -WorkingDirectory $GptSovitsDir -WindowStyle Minimized
    Write-Host "Started GPT-SoVITS api_v2 on http://127.0.0.1:$GptSovitsPort"
}

# Start Applio VC Worker if directory and worker script exist
if ((Test-Path $ApplioDir) -and (Test-Path $OmniVoiceWorker) -and -not (Test-HttpOk "http://127.0.0.1:$ApplioPort/health")) {
    $rvcPy = Join-Path $ApplioDir "env\python.exe"
    if (-not (Test-Path $rvcPy)) { $rvcPy = Join-Path $ApplioDir "runtime\python.exe" }
    if (-not (Test-Path $rvcPy)) { $rvcPy = "python" }
    Start-Process -FilePath $rvcPy -ArgumentList @($OmniVoiceWorker, "--host", "127.0.0.1", "--port", "$ApplioPort", "--applio-root", $ApplioDir, "--device", $Device) -WorkingDirectory $ApplioDir -WindowStyle Minimized
    Write-Host "Started Applio RVC Worker on http://127.0.0.1:$ApplioPort"
}
