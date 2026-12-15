# Copy the Go listener files to /LKG/realtime-streaming/ over SSH.

param(
    [Parameter(Mandatory = $false, Position = 0)]
    [string]$User,
    [Parameter(Mandatory = $false, Position = 1)]
    [string]$GoIp
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Here "go"
. (Join-Path $Here "go_ssh.ps1")

function Fail([string]$Message) {
    Write-Host $Message
    Write-Host "Copy go/ onto the SD card or USB stick as /LKG/realtime-streaming/ if SSH is unavailable."
    Write-Host "Start and stop can also be done on the Go itself."
    exit 1
}

$targetInfo = Resolve-GoTarget -User $User -GoIp $GoIp -Here $Here
if ($null -eq $targetInfo) {
    Fail "usage: upload_go_server.ps1 [<ssh-user> <go-ip>]. Set GO_USER and GO_IP in .env, or pass both arguments."
}

if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Fail "ssh was not found."
}
if (-not (Get-Command scp -ErrorAction SilentlyContinue)) {
    Fail "scp was not found."
}
if (-not (Test-GoSshKey)) {
    Fail "SSH key was not found."
}

$sshArgs = Get-GoSshArgs -Here $Here
$scpArgs = Get-GoSshArgs -Here $Here -Scp
$target = "$($targetInfo.User)@$($targetInfo.GoIp)"
& ssh @sshArgs $target "mkdir -p /LKG/realtime-streaming"
if ($LASTEXITCODE -ne 0) {
    Fail "Could not reach the Go or SSH login failed."
}

$stage = New-GoUploadStage $Src
try {
    $files = @(
        (Join-Path $stage "listener.py"),
        (Join-Path $stage "display.py"),
        (Join-Path $stage "reconstruct.py"),
        (Join-Path $stage "align32.so"),
        (Join-Path $stage "align64.so"),
        (Join-Path $stage "protocol.py"),
        (Join-Path $stage "config.json"),
        (Join-Path $stage "start_listener.sh"),
        (Join-Path $stage "stop_listener.sh"),
        (Join-Path $stage "README.md")
    )
    & scp @scpArgs @files "${target}:/LKG/realtime-streaming/"
    if ($LASTEXITCODE -ne 0) {
        Fail "Could not copy the listener files."
    }
} finally {
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "Uploaded listener files to /LKG/realtime-streaming/"
