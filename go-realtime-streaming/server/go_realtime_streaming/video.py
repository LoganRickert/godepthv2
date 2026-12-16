"""Probe a clip, decode paced RGB frames, and crop the 176×256 portrait window."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from godepthv2.geometry import INPUT_H, INPUT_W, MARGIN, TILE_W, resize_rgb, window_origin

FPS = 24.0
MIN_ZOOM = 1.0
DEFAULT_ZOOM = MIN_ZOOM
PANEL_ASPECT = 1440 / 2560
MAX_ZOOM = 8.0


def frame_rate(value: str | None) -> float | None:
    """Parse an ffprobe ratio such as ``30000/1001``. Zero and missing rates are empty."""

    if not value or value in {"0/0", "N/A"}:
        return None
    num, _, den = value.partition("/")
    try:
        denominator = float(den or 1)
        numerator = float(num)
    except ValueError:
        return None
    if denominator == 0 or numerator <= 0:
        return None
    return numerator / denominator


def probe_video(path: Path) -> dict:
    """Read display size, rotation, and duration from one video file."""

    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,start_time:stream_side_data=rotation",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    payload = json.loads(raw)
    stream = payload["streams"][0]
    rotation = 0
    for item in stream.get("side_data_list") or []:
        if "rotation" in item:
            rotation = int(item["rotation"])
    width = int(stream["width"])
    height = int(stream["height"])
    if abs(rotation) % 180 == 90:
        width, height = height, width
    duration = 0.0
    if payload.get("format") and payload["format"].get("duration"):
        duration = float(payload["format"]["duration"])
    rate = frame_rate(stream.get("avg_frame_rate")) or frame_rate(stream.get("r_frame_rate")) or FPS
    start_s = 0.0
    raw_start = stream.get("start_time")
    if raw_start not in (None, "N/A", ""):
        try:
            start_s = float(raw_start)
        except (TypeError, ValueError):
            start_s = 0.0
    return {
        "path": str(path),
        "width": width,
        "height": height,
        "rotation": rotation,
        "duration_s": duration,
        "start_s": start_s,
        "fps": rate,
    }


def fit_height_zoom(width: int, height: int) -> float:
    """Scale the full frame until its top and bottom meet the panel edges."""
    if height <= 0:
        return MIN_ZOOM
    return max(MIN_ZOOM, width / (height * PANEL_ASPECT))


def _viewport(width: int, height: int, zoom: float | None) -> tuple[int, int]:
    """Visible panel bounds in source pixels, including any black bars."""
    scale = DEFAULT_ZOOM if zoom is None else max(MIN_ZOOM, zoom)
    view_w = max(width, height * PANEL_ASPECT) / scale
    return max(1, round(view_w)), max(1, round(view_w / PANEL_ASPECT))


def crop_size(width: int, height: int, zoom: float | None) -> tuple[int, int, bool]:
    """Visible source dimensions and whether the image needs padding."""
    w, h = _viewport(width, height, zoom)
    return min(width, w), min(height, h), w > width or h > height


def window_travel(width: int, height: int, zoom: float | None = None) -> int:
    """Available horizontal travel of the visible frame."""
    return width - crop_size(width, height, zoom)[0]


def _framing(frame, offset_x, zoom):
    height, width = frame.shape[:2]
    w, h = _viewport(width, height, zoom)
    x, y = window_origin(width, height, min(width, w), min(height, h), x=offset_x)
    return x, y, w, h


def extract_window(frame: np.ndarray, offset_x: int | None = None, zoom: float | None = None) -> np.ndarray:
    """Fit the visible tile first, then supply extra context for parallax."""
    height, width = frame.shape[:2]
    x, y, w, h = _framing(frame, offset_x, zoom)
    visible_w = min(width, w)
    visible_h = min(height, h)
    out_w = max(1, round(TILE_W * visible_w / w))
    out_h = max(1, round(INPUT_H * visible_h / h))
    top = (INPUT_H - out_h) // 2
    left = MARGIN + (TILE_W - out_w) // 2
    window = np.zeros((INPUT_H, INPUT_W, 3), dtype=np.uint8)
    rows = window[top:top + out_h]
    crop = frame[y:y + visible_h]
    rows[:, left:left + out_w] = resize_rgb(crop[:, x:x + visible_w], out_w, out_h)
    if w <= width:
        # Use real neighboring pixels where possible. Replicate the outermost
        # column only where a view would otherwise sample outside the source.
        margin = max(1, round(w * MARGIN / TILE_W))
        right = x + visible_w
        rows[:, :MARGIN] = rows[:, MARGIN:MARGIN + 1]
        rows[:, -MARGIN:] = rows[:, -MARGIN - 1:-MARGIN]
        for start, end, edge in ((max(0, x - margin), x, MARGIN),
                                 (right, min(width, right + margin), MARGIN + TILE_W)):
            if end > start:
                count = max(1, round((end - start) * MARGIN / margin))
                dest = edge - count if end == x else edge
                rows[:, dest:dest + count] = resize_rgb(crop[:, start:end], count, out_h)
    return window


def preview_frame(frame: np.ndarray, offset_x: int | None = None, zoom: float | None = None) -> np.ndarray:
    """Show the panel framing without the hidden parallax margins."""
    x, y, w, h = _framing(frame, offset_x, zoom)
    crop = frame[y:y + h, x:x + w]
    dh, dw = h - crop.shape[0], w - crop.shape[1]
    if not dh and not dw:
        return np.ascontiguousarray(crop)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[dh // 2:dh // 2 + crop.shape[0], dw // 2:dw // 2 + crop.shape[1]] = crop
    return canvas


def first_frame(path: Path) -> np.ndarray:
    """Decode the first display-oriented RGB frame of a clip."""

    info = probe_video(path)
    width = int(info["width"])
    height = int(info["height"])
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    expected = width * height * 3
    if len(raw) < expected:
        raise RuntimeError("ffmpeg did not return a complete first frame")
    return np.frombuffer(raw[:expected], dtype=np.uint8).reshape(height, width, 3).copy()


class PacedStream:
    """Decode display-oriented RGB frames.

    ``fps`` resamples the clip, which is what the live 24 fps stream wants.
    ``None`` keeps every source frame for an offline export.
    """

    def __init__(self, path: Path, width: int, height: int, fps: float | None = FPS) -> None:
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        self._pool = [np.empty((height, width, 3), np.uint8) for _ in range(6)]
        self._free = list(self._pool)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
        ]
        if fps is not None:
            command.extend(["-vf", f"fps={fps:g}"])
        command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        self.proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self) -> np.ndarray | None:
        """Return the next RGB frame, or None at the end of the clip."""

        assert self.proc.stdout is not None
        if self._free:
            frame = self._free.pop()
        else:
            frame = np.empty((self.height, self.width, 3), np.uint8)
            self._pool.append(frame)
        view = memoryview(frame).cast("B")
        got = 0
        while got < self.frame_bytes:
            n = self.proc.stdout.readinto(view[got:])
            if not n:
                self.release(frame)
                if got == 0:
                    return None
                err = b""
                if self.proc.stderr is not None:
                    err = self.proc.stderr.read()
                raise RuntimeError(
                    f"short frame {got} of {self.frame_bytes}: {err.decode(errors='replace')}"
                )
            got += n
        return frame

    def release(self, frame: np.ndarray | None) -> None:
        """Return a decoded frame buffer to the pool after the consumer is done."""

        if frame is None:
            return
        if any(frame is buf for buf in self._pool) and all(frame is not held for held in self._free):
            self._free.append(frame)

    def close(self) -> None:
        """Stop ffmpeg and close the decode pipes."""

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


class PrefetchStream:
    """Read the next video frame on a background thread while the current frame runs."""

    def __init__(self, stream: PacedStream) -> None:
        import queue
        import threading

        self.stream = stream
        self.frames: queue.Queue = queue.Queue(maxsize=2)
        self.closed = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="decode-prefetch", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        import queue

        # Switching clips while paused can leave the prefetch queue full.
        while not self.closed.is_set():
            try:
                frame = self.stream.read()
            except BaseException as exc:  # noqa: BLE001 - propagate reader error to consumer
                self.error = exc
                frame = None
            while not self.closed.is_set():
                try:
                    self.frames.put(frame, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if frame is None:
                return

    def read(self):
        """Return the next prefetched frame."""

        frame = self.frames.get()
        if self.error is not None:
            raise self.error
        return frame

    def release(self, frame) -> None:
        """Return a consumed frame buffer to the decoder pool."""

        self.stream.release(frame)

    def close(self) -> None:
        """Stop the decoder and wait for the prefetch thread."""

        self.closed.set()
        self.stream.close()
        self.thread.join(timeout=2)
