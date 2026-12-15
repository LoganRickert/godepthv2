"""Local .env loading checks for the Go SSH scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / ".env.example"
GIT_SH = Path(r"C:\Program Files\Git\bin\sh.exe")


def powershell() -> str:
    return shutil.which("powershell") or shutil.which("pwsh") or "powershell"


class TestEnvExample(unittest.TestCase):
    def test_example_lists_go_ssh_fields(self) -> None:
        text = EXAMPLE.read_text(encoding="utf-8")
        for key in ("GO_USER", "GO_IP", "GO_SSH_KEY", "GO_PASSWORD", "GO_SSH_PORT"):
            self.assertIn(f"{key}=", text)
        self.assertNotIn("192.168.", text)
        self.assertNotIn("password123", text.lower())


class TestPowerShellEnv(unittest.TestCase):
    def run_loader(self, env_text: str, extra: str = "") -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(env_text, encoding="utf-8")
            script = f"""
$ErrorActionPreference = 'Stop'
. '{ROOT / "go_ssh.ps1"}'
Import-GoDotEnv '{env_path}'
{extra}
$target = Resolve-GoTarget -User '' -GoIp '' -Here '{tmp}'
if ($null -eq $target) {{ Write-Output 'missing' }} else {{ Write-Output ($target.User + ' ' + $target.GoIp) }}
Write-Output ('port=' + (Get-GoSshPort))
Write-Output ('key=' + (Get-GoSshKey))
"""
            clean = os.environ.copy()
            for key in ("GO_USER", "GO_IP", "GO_SSH_KEY", "GO_PASSWORD", "GO_SSH_PORT"):
                clean.pop(key, None)
            return subprocess.run(
                [powershell(), "-NoProfile", "-Command", script],
                check=False,
                capture_output=True,
                text=True,
                env=clean,
            )

    def test_loads_user_ip_key_and_port(self) -> None:
        result = self.run_loader(
            "GO_USER=go-user\nGO_IP=go-device\nGO_SSH_KEY=keys/go_id\nGO_SSH_PORT=2222\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        self.assertEqual(lines[0], "go-user go-device")
        self.assertEqual(lines[1], "port=2222")
        self.assertEqual(lines[2], "key=keys/go_id")

    def test_cli_values_override_env(self) -> None:
        result = self.run_loader(
            "GO_USER=file-user\nGO_IP=file-host\n",
            extra="$target = Resolve-GoTarget -User 'cli-user' -GoIp 'cli-host' -Here '.'\nWrite-Output ($target.User + ' ' + $target.GoIp)\nexit 0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cli-user cli-host", result.stdout)

    def test_missing_user_and_ip(self) -> None:
        result = self.run_loader("GO_SSH_PORT=22\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("missing", result.stdout)


class TestPosixEnv(unittest.TestCase):
    def test_posix_loader_reads_env(self) -> None:
        sh = shutil.which("sh")
        if sh is None and GIT_SH.is_file():
            sh = str(GIT_SH)
        if sh is None:
            self.skipTest("POSIX shell is not available")
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("GO_USER=go-user\nGO_IP=go-device\nGO_SSH_PORT=2200\n", encoding="utf-8")
            helper = (ROOT / "go_ssh.sh").as_posix()
            script = (
                f". '{helper}'\n"
                f"resolve_go_target '{Path(tmp).as_posix()}' '' ''\n"
                "printf '%s %s %s\\n' \"$USER_NAME\" \"$GO_IP\" \"$(go_ssh_port)\"\n"
            )
            clean = os.environ.copy()
            for key in ("GO_USER", "GO_IP", "GO_SSH_KEY", "GO_PASSWORD", "GO_SSH_PORT"):
                clean.pop(key, None)
            result = subprocess.run(
                [sh, "-c", script],
                check=False,
                capture_output=True,
                text=True,
                env=clean,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "go-user go-device 2200")


class TestAskPassHelpers(unittest.TestCase):
    def test_helpers_print_password_from_environment(self) -> None:
        env = os.environ.copy()
        env["GO_PASSWORD"] = "local-secret"
        cmd = subprocess.run(
            [str(ROOT / "go_ssh_askpass.cmd")],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            shell=True,
        )
        self.assertEqual(cmd.returncode, 0, cmd.stderr)
        self.assertEqual(cmd.stdout.strip(), "local-secret")


class TestUploadLineEndings(unittest.TestCase):
    def test_powershell_stage_writes_unix_shell_scripts(self) -> None:
        script = f"""
$ErrorActionPreference = 'Stop'
. '{ROOT / "go_ssh.ps1"}'
$stage = New-GoUploadStage '{ROOT / "go"}'
$bytes = [System.IO.File]::ReadAllBytes((Join-Path $stage 'start_listener.sh'))
foreach ($name in 'align32.so', 'align64.so') {{
    $source = Get-FileHash -LiteralPath (Join-Path '{ROOT / "go"}' $name)
    $copy = Get-FileHash -LiteralPath (Join-Path $stage $name)
    if ($source.Hash -ne $copy.Hash) {{ throw "Bad receiver library copy" }}
}}
$cr = @($bytes | Where-Object {{ $_ -eq 13 }}).Count
Write-Output ('stage=' + $stage)
Write-Output ('cr=' + $cr)
Remove-Item -LiteralPath $stage -Recurse -Force
"""
        result = subprocess.run(
            [powershell(), "-NoProfile", "-Command", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cr=0", result.stdout)

    def test_posix_stage_writes_unix_shell_scripts(self) -> None:
        sh = shutil.which("sh")
        if sh is None and GIT_SH.is_file():
            sh = str(GIT_SH)
        if sh is None:
            self.skipTest("POSIX shell is not available")
        with tempfile.TemporaryDirectory() as tmp:
            helper = (ROOT / "go_ssh.sh").as_posix()
            src = (ROOT / "go").as_posix()
            stage = Path(tmp).as_posix()
            script = (
                f". '{helper}'\n"
                f"stage_go_upload '{src}' '{stage}'\n"
                f"if grep -q $'\\r' '{stage}/start_listener.sh'; then echo cr=1; else echo cr=0; fi\n"
            )
            result = subprocess.run(
                [sh, "-c", script],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cr=0", result.stdout)


class TestScriptUsage(unittest.TestCase):
    def test_powershell_scripts_require_user_and_ip(self) -> None:
        clean = os.environ.copy()
        for key in ("GO_USER", "GO_IP", "GO_SSH_KEY", "GO_PASSWORD", "GO_SSH_PORT"):
            clean.pop(key, None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("upload_go_server.ps1", "go_ssh.ps1", "go_ssh_askpass.cmd"):
                shutil.copy2(ROOT / name, folder / name)
            result = subprocess.run(
                [powershell(), "-NoProfile", "-File", str(folder / "upload_go_server.ps1")],
                check=False,
                capture_output=True,
                text=True,
                env=clean,
                cwd=str(folder),
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GO_USER", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
