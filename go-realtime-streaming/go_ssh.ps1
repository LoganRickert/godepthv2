# Shared .env loading and SSH argument helpers for the Go scripts.

function Import-GoDotEnv([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    foreach ($raw in Get-Content -LiteralPath $Path) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#")) {
            continue
        }
        $eq = $line.IndexOf("=")
        if ($eq -lt 1) {
            continue
        }
        $key = $line.Substring(0, $eq).Trim()
        $value = $line.Substring($eq + 1).Trim()
        if (
            ($value.StartsWith('"') -and $value.EndsWith('"') -and $value.Length -ge 2) -or
            ($value.StartsWith("'") -and $value.EndsWith("'") -and $value.Length -ge 2)
        ) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        $current = [Environment]::GetEnvironmentVariable($key)
        if (-not [string]::IsNullOrWhiteSpace($current)) {
            continue
        }
        Set-Item -Path "Env:$key" -Value $value
    }
}

function Resolve-GoTarget {
    param(
        [string]$User,
        [string]$GoIp,
        [string]$Here
    )

    Import-GoDotEnv (Join-Path $Here ".env")
    if ([string]::IsNullOrWhiteSpace($User)) {
        $User = [string]$env:GO_USER
    }
    if ([string]::IsNullOrWhiteSpace($GoIp)) {
        $GoIp = [string]$env:GO_IP
    }
    $User = $User.Trim()
    $GoIp = $GoIp.Trim()
    if (-not $User -or -not $GoIp) {
        return $null
    }
    return @{
        User = $User
        GoIp = $GoIp
    }
}

function Get-GoSshPort {
    $port = [string]$env:GO_SSH_PORT
    if ([string]::IsNullOrWhiteSpace($port)) {
        return "22"
    }
    return $port.Trim()
}

function Get-GoSshKey {
    $key = [string]$env:GO_SSH_KEY
    if ([string]::IsNullOrWhiteSpace($key)) {
        return ""
    }
    return $key.Trim()
}

function Test-GoInteractive {
    try {
        return [Environment]::UserInteractive -and -not [Console]::IsInputRedirected
    } catch {
        return $false
    }
}

function Enable-GoAskPass([string]$Here) {
    if ([string]::IsNullOrWhiteSpace($env:GO_PASSWORD)) {
        return
    }
    $helper = Join-Path $Here "go_ssh_askpass.cmd"
    $env:SSH_ASKPASS = $helper
    $env:SSH_ASKPASS_REQUIRE = "force"
    if ([string]::IsNullOrWhiteSpace($env:DISPLAY)) {
        $env:DISPLAY = "unused"
    }
}

function Get-GoSshArgs {
    param(
        [string]$Here,
        [switch]$Scp
    )

    $sshArgs = @("-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=accept-new")
    $port = Get-GoSshPort
    if ($port -and $port -ne "22") {
        if ($Scp) {
            $sshArgs += @("-P", $port)
        } else {
            $sshArgs += @("-p", $port)
        }
    }
    $key = Get-GoSshKey
    if ($key) {
        $sshArgs += @("-i", $key, "-o", "IdentitiesOnly=yes")
    }
    $hasPassword = -not [string]::IsNullOrWhiteSpace($env:GO_PASSWORD)
    if (-not (Test-GoInteractive) -and -not $hasPassword) {
        $sshArgs += @("-o", "BatchMode=yes")
    }
    Enable-GoAskPass $Here
    return $sshArgs
}

function Test-GoSshKey {
    $key = Get-GoSshKey
    if (-not $key) {
        return $true
    }
    return Test-Path -LiteralPath $key
}

function Convert-GoUnixFile([string]$Source, [string]$Dest) {
    $bytes = [System.IO.File]::ReadAllBytes($Source)
    $text = [System.Text.Encoding]::UTF8.GetString($bytes)
    $text = $text -replace "`r`n", "`n" -replace "`r", "`n"
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($Dest, $text, $utf8)
}

function New-GoUploadStage([string]$Src) {
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) ("go-realtime-upload-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $stage | Out-Null
    $names = @(
        "listener.py",
        "display.py",
        "reconstruct.py",
        "align32.so",
        "align64.so",
        "protocol.py",
        "config.json",
        "start_listener.sh",
        "stop_listener.sh",
        "README.md"
    )
    foreach ($name in $names) {
        $from = Join-Path $Src $name
        $to = Join-Path $stage $name
        if ($name.EndsWith(".sh")) {
            Convert-GoUnixFile $from $to
        } else {
            Copy-Item -LiteralPath $from -Destination $to
        }
    }
    return $stage
}
