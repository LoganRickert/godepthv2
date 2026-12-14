"""Decode clip audio to 48 kHz stereo and apply a dB gain."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from go_realtime_streaming.protocol import AUDIO_CHANNELS, AUDIO_CHUNK_MS, AUDIO_RATE

DEFAULT_VOLUME_DB = -18.0


def apply_gain(pcm: bytes, volume_db: float) -> bytes:
    """Scale 16-bit PCM by a dB gain and clip to the int16 range."""

    if not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    samples *= np.float32(10.0 ** (float(volume_db) / 20.0))
    clipped = np.clip(samples, -32768, 32767).astype(np.int16)
    return clipped.tobytes()


class AudioPipe:
    """Read 40 ms chunks of 48 kHz stereo PCM from a clip."""

    def __init__(self, path: Path) -> None:
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vn",
                "-ac",
                str(AUDIO_CHANNELS),
                "-ar",
                str(AUDIO_RATE),
                "-f",
                "s16le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.chunk = int(AUDIO_RATE * AUDIO_CHANNELS * 2 * AUDIO_CHUNK_MS / 1000)

    def read(self) -> bytes | None:
        """Return the next PCM chunk, or None at the end of the audio."""

        assert self.proc.stdout is not None
        blob = self.proc.stdout.read(self.chunk)
        if not blob:
            return None
        return blob

    def close(self) -> None:
        """Stop ffmpeg and close the audio pipes."""

        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        if self.proc.stdout is not None:
            self.proc.stdout.close()
            self.proc.stdout = None
        if self.proc.stderr is not None:
            self.proc.stderr.close()
            self.proc.stderr = None
