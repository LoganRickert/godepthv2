# Stop the Go listener, restore the stock player, and close the SSH session.

param(
    [Parameter(Mandatory = $false, Position = 0)]
    [string]$User,
    [Parameter(Mandatory = $false, Position = 1)]
    [string]$GoIp
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $Here "go_ssh.ps1")

function Fail([string]$Message) {
    Write-Host $Message
    Write-Host "Copy go/ onto the SD card or USB stick as /LKG/realtime-streaming/ if SSH is unavailable."
    Write-Host "Stop the listener on the Go with: sh /LKG/realtime-streaming/stop_listener.sh"
    exit 1
}

$targetInfo = Resolve-GoTarget -User $User -GoIp $GoIp -Here $Here
if ($null -eq $targetInfo) {
    Fail "usage: stop_go_server.ps1 [<ssh-user> <go-ip>]. Set GO_USER and GO_IP in .env, or pass both arguments."
}

if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Fail "ssh was not found."
}
if (-not (Test-GoSshKey)) {
    Fail "SSH key was not found."
}

$sshArgs = Get-GoSshArgs -Here $Here
& ssh @sshArgs "$($targetInfo.User)@$($targetInfo.GoIp)" "sh /LKG/realtime-streaming/stop_listener.sh"
if ($LASTEXITCODE -ne 0) {
    Fail "Could not stop the Go listener."
}

Write-Host "Go listener stopped."
