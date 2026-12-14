"""Load the go-realtime-streaming unit tests from the public test suite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STREAM = ROOT / "go-realtime-streaming"
sys.path.insert(0, str(STREAM / "server"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(STREAM / "tests"))

from test_audio_device import TestAudioDevice
from test_audio_select import TestAudioSelect
from test_audio_sync import TestAudioSync
from test_hold import TestHold
from test_checkpoint import TestCheckpointChoice
from test_calibration import TestCalibration
from test_depth import TestDepth
from test_discovery import TestDiscovery
from test_env import (
    TestAskPassHelpers,
    TestEnvExample,
    TestPosixEnv,
    TestPowerShellEnv,
    TestScriptUsage,
    TestUploadLineEndings,
)
from test_protocol import TestProtocol
from test_quality import TestQualityFloor
from test_rate import TestListenerReady, TestRateWindow
from test_zoom import TestZoom

__all__ = [
    "TestAskPassHelpers",
    "TestAudioDevice",
    "TestAudioSelect",
    "TestAudioSync",
    "TestHold",
    "TestCalibration",
    "TestCheckpointChoice",
    "TestDepth",
    "TestDiscovery",
    "TestEnvExample",
    "TestPosixEnv",
    "TestPowerShellEnv",
    "TestProtocol",
    "TestQualityFloor",
    "TestListenerReady",
    "TestRateWindow",
    "TestScriptUsage",
    "TestUploadLineEndings",
    "TestZoom",
]


if __name__ == "__main__":
    unittest.main()
