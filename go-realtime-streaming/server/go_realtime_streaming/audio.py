"""Decode clip audio to 48 kHz stereo and apply a dB gain."""

from __future__ import annotations

import json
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


def parse_decoder_names(text: str) -> set[str]:
    """Return audio decoder names from `ffmpeg -decoders` output."""

    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        flags = parts[0]
        if len(flags) >= 2 and flags[0] == "A" and "D" in flags:
            names.add(parts[1])
    return names


def choose_audio_stream(streams: list[dict], decoders: set[str]) -> int | None:
    """Return the container index of the first audio track ffmpeg can decode.

    iPhone clips often put Apple spatial audio (APAC) first and a stereo AAC
    track second. APAC has no decoder here, so the AAC track is the one to use.
    """

    for stream in streams:
        codec = str(stream.get("codec_name") or "")
        if codec and codec in decoders and "index" in stream:
            return int(stream["index"])
    return None


def stream_start_s(stream: dict) -> float:
    """Return a stream start time in seconds, or 0 when the container omits it."""

    raw = stream.get("start_time")
    if raw in (None, "N/A", ""):
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def audio_media_offset_ms(video_start_s: float, audio_start_s: float) -> int:
    """Return audio media time minus video media time at the shared origin."""

    return int(round((float(audio_start_s) - float(video_start_s)) * 1000.0))


def audio_chunk_late(chunk_ms: int, now_ms: float, slack_ms: int = AUDIO_CHUNK_MS) -> bool:
    """Return whether a chunk is more than one chunk behind the shared media clock."""

    return float(now_ms) > float(chunk_ms) + float(slack_ms)


def probe_audio_streams(path: Path) -> list[dict]:
    """List audio tracks as ffprobe reports them."""

    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index,codec_name,start_time",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    payload = json.loads(raw)
    streams = payload.get("streams") or []
    if not isinstance(streams, list):
        return []
    return [stream for stream in streams if isinstance(stream, dict)]


def ffmpeg_decoder_names() -> set[str]:
    """Return the audio codecs this ffmpeg build can decode."""

    raw = subprocess.check_output(["ffmpeg", "-hide_banner", "-decoders"], text=True, stderr=subprocess.STDOUT)
    return parse_decoder_names(raw)


class AudioPipe:
    """Read 40 ms chunks of 48 kHz stereo PCM from a clip."""

    def __init__(self, path: Path) -> None:
        self.error = ""
        self.proc: subprocess.Popen | None = None
        self.chunk = int(AUDIO_RATE * AUDIO_CHANNELS * 2 * AUDIO_CHUNK_MS / 1000)
        self.start_s = 0.0
        streams = probe_audio_streams(path)
        chosen = choose_audio_stream(streams, ffmpeg_decoder_names()) if streams else None
        if chosen is not None:
            for stream in streams:
                if int(stream.get("index") or -1) == chosen:
                    self.start_s = stream_start_s(stream)
                    break
        if streams and chosen is None:
            codecs = ", ".join(str(stream.get("codec_name") or "unknown") for stream in streams)
            self.error = f"no decodable audio track ({codecs})"
            return
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
        ]
        if chosen is not None:
            command.extend(["-map", f"0:{chosen}"])
        command.extend(
            [
                "-vn",
                "-ac",
                str(AUDIO_CHANNELS),
                "-ar",
                str(AUDIO_RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        self.proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self) -> bytes | None:
        """Return the next PCM chunk, or None at the end of the audio."""

        if self.proc is None or self.proc.stdout is None:
            return None
        blob = self.proc.stdout.read(self.chunk)
        if not blob:
            return None
        return blob

    def close(self) -> None:
        """Stop ffmpeg and close the audio pipes."""

        if self.proc is None:
            return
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
