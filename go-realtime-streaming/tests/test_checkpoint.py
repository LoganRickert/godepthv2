"""Checkpoint selection for the streamer window."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from go_realtime_streaming.gui import launch_checkpoint, parse_gui_args
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT, MODEL_CHECKPOINTS, resolve_checkpoint


class TestCheckpointChoice(unittest.TestCase):
    def test_default_is_godepth_v2(self) -> None:
        self.assertEqual(resolve_checkpoint(), DEFAULT_CHECKPOINT)
        self.assertEqual(DEFAULT_CHECKPOINT.name, "godepth-v2.pt")

    def test_model_names_select_released_files(self) -> None:
        self.assertEqual(resolve_checkpoint("v2m"), MODEL_CHECKPOINTS["v2m"])
        self.assertEqual(MODEL_CHECKPOINTS["v2m"].name, "godepth-v2m.pt")
        self.assertTrue(MODEL_CHECKPOINTS["v2m"].is_file())

    def test_checkpoint_flag_overrides_model(self) -> None:
        chosen = Path("custom.pt")
        self.assertEqual(resolve_checkpoint("v2m", chosen), chosen)

    def test_launch_flag_selects_v2m(self) -> None:
        args, unknown = parse_gui_args(["--model", "v2m"])
        self.assertEqual(unknown, [])
        self.assertEqual(launch_checkpoint(args), MODEL_CHECKPOINTS["v2m"])


if __name__ == "__main__":
    unittest.main()
