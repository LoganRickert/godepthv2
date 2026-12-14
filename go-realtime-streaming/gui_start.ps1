# Open the host streaming window from this folder's Python venv.

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Here

function Fail([string]$Message) {
    Write-Host $Message
    exit 1
}

$Python = Join-Path $Here ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    Fail "Python venv was not found. Create .venv and install the packages first."
}

& $Python -m go_realtime_streaming.gui @args
exit $LASTEXITCODE
