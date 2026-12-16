"""Quilt export settings come from the env file, then flags replace them."""

from __future__ import annotations

import argparse
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from go_realtime_streaming.dotenv import EXPORT_ENV_KEYS, merged_export_env
from go_realtime_streaming.export import DEFAULT_CRF, PLAYER_SIZE, export_video_command, resolve_export_settings
from go_realtime_streaming.video import frame_rate


class EnvGuard:
    """Hide export env keys for one assertion, then put the originals back."""

    def __enter__(self) -> dict[str, str | None]:
        self.saved = {key: os.environ.get(key) for key in EXPORT_ENV_KEYS}
        for key in EXPORT_ENV_KEYS:
            os.environ.pop(key, None)
        return self.saved

    def __exit__(self, *_) -> None:
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def namespace(**overrides) -> argparse.Namespace:
    values = {
        "calibration": None,
        "zoom": None,
        "offset_x": None,
        "focus": None,
        "depth": None,
        "depth_ease": None,
        "checkpoint": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class TestExportSettings(unittest.TestCase):
    def test_file_values_apply_until_a_flag_replaces_them(self) -> None:
        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "GO_CALIBRATION=calib/visual.json",
                        "GO_ZOOM=1.5",
                        "GO_CHECKPOINT=weights/from-file.pt",
                        "GO_DEPTH=40",
                    ]
                ),
                encoding="utf-8",
            )
            with EnvGuard():
                env = merged_export_env(env_path)
        settings = resolve_export_settings(
            namespace(calibration=Path("from-cli.json")),
            env,
        )
        self.assertEqual(settings.calibration, Path("from-cli.json"))
        self.assertEqual(settings.zoom, 1.5)
        self.assertEqual(settings.checkpoint, Path("weights/from-file.pt"))
        self.assertEqual(settings.depth, 40.0)

    def test_process_environment_replaces_the_file(self) -> None:
        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("GO_ZOOM=1.5\nGO_CALIBRATION=file.json\n", encoding="utf-8")
            with EnvGuard():
                os.environ["GO_ZOOM"] = "2.5"
                env = merged_export_env(env_path)
        settings = resolve_export_settings(namespace(), env)
        self.assertEqual(settings.zoom, 2.5)
        self.assertEqual(settings.calibration, Path("file.json"))

    def test_offline_video_keeps_source_rate_and_raises_h264_quality(self) -> None:
        self.assertEqual(frame_rate("30000/1001"), 30000 / 1001)
        self.assertIsNone(frame_rate("0/0"))
        command = export_video_command(Path("clip.mov"), Path("out.mp4"), 1440, 2560, 29.97, True)
        self.assertIn("-crf", command)
        self.assertEqual(command[command.index("-crf") + 1], str(DEFAULT_CRF))
        self.assertEqual(DEFAULT_CRF, 23)
        sharper = export_video_command(Path("clip.mov"), Path("out.mp4"), 1440, 2304, 29.97, False, crf=16)
        self.assertEqual(sharper[sharper.index("-crf") + 1], "16")
        self.assertEqual(PLAYER_SIZE, (1440, 2304))
        self.assertNotIn("-vf", command)
        self.assertEqual(command[command.index("-r") + 1], "29.970000")
        self.assertIn("clip.mov", command)


if __name__ == "__main__":
    unittest.main()
