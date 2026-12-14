"""Repository hygiene checks: prevent local paths, private IPs, secrets, and raw video files."""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "managed_components", ".venv"}
BINARY_SUFFIXES = {".pt", ".onnx", ".espdl", ".pdf", ".png", ".jpg", ".jpeg", ".bin", ".pyc", ".pyd", ".so"}
DISALLOWED_FILE_NAMES = {".env", "wifi_config.h", "wifi_secret.h"}
DISALLOWED_VIDEO_SUFFIXES = {".mov", ".mp4", ".avi", ".mkv"}


def is_gitignored(path: Path) -> bool:
    """Return True when Git ignores this local file."""

    try:
        completed = subprocess.run(
            ["git", "check-ignore", "-q", "--", str(path)],
            cwd=ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return path.name == ".env"
    return completed.returncode == 0


def skip_local_secret(path: Path) -> bool:
    """Keep a gitignored .env out of the public hygiene scan."""

    return path.name == ".env" and is_gitignored(path)

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\(?:Users|datasets|home|git)\\", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("rfc1918_10_ip", re.compile(r"\b10\.(?:\d{1,3}\.){2}\d{1,3}\b")),
    ("rfc1918_192_ip", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_172_ip", re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    ("secret_header_include", re.compile(r'#include\s+"[^"]*secret[^"]*\.h"', re.IGNORECASE)),
    ("camera_clip_name", re.compile(r"\bIMG_\d+", re.IGNORECASE)),
]


class TestHygiene(unittest.TestCase):
    def test_no_secret_or_video_files(self) -> None:
        bad_files: list[str] = []
        for path in sorted(ROOT.rglob("*")):
            if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if skip_local_secret(path):
                continue
            if path.name in DISALLOWED_FILE_NAMES or path.suffix.lower() in DISALLOWED_VIDEO_SUFFIXES:
                bad_files.append(rel)
        self.assertEqual(bad_files, [], f"disallowed files present: {bad_files}")

    def test_no_local_paths_private_ips_or_secret_refs(self) -> None:
        hits: list[tuple[str, str, str]] = []
        for path in sorted(ROOT.rglob("*")):
            if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
                continue
            if skip_local_secret(path):
                continue
            if path.suffix.lower() in BINARY_SUFFIXES:
                continue
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in PATTERNS:
                match = pattern.search(text)
                if match is not None:
                    hits.append((rel, label, match.group(0)))
        self.assertEqual(hits, [], f"hygiene violations found: {hits}")


if __name__ == "__main__":
    unittest.main()
