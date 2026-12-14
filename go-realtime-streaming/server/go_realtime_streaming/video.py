"""Probe a clip, decode paced RGB frames, and crop the 176×256 portrait window."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from godepthv2.geometry import INPUT_H, INPUT_W, resize_rgb, window_origin

FPS = 24.0
MIN_ZOOM = 1.0
MAX_ZOOM = 8.0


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
    }


def frame_zoom(width: int, height: int) -> float:
    """Zoom where the video top and bottom meet the portrait frame.

    Zoom 1.0 is the width fit: the left and right edges of the video meet the
    left and right edges of the frame. A landscape video is shorter than the
    frame at that zoom, so the default is higher and crops the sides.
    """

    if width <= 0 or height <= 0:
        return MIN_ZOOM
    return max(MIN_ZOOM, (width * INPUT_H) / (height * INPUT_W))


def crop_size(width: int, height: int, zoom: float) -> tuple[int, int, bool]:
    """Source crop for one zoom. The flag is set when the frame needs letterboxing."""

    zoom = max(MIN_ZOOM, float(zoom))
    crop_w = max(1, min(width, int(round(width / zoom))))
    ideal_h = crop_w * INPUT_H / INPUT_W
    if ideal_h > height + 1.0:
        return crop_w, height, True
    if abs(ideal_h - height) <= 1.0:
        return crop_w, height, False
    crop_h = max(1, min(height, int(round(ideal_h))))
    return crop_w, crop_h, False


def window_travel(width: int, height: int, zoom: float | None = None) -> int:
    """Return how far the portrait window can slide on the X axis."""

    if zoom is None:
        zoom = frame_zoom(width, height)
    crop_w, _crop_h, _letterbox = crop_size(width, height, zoom)
    return max(width - crop_w, 0)


def extract_window(frame: np.ndarray, offset_x: int | None = None, zoom: float | None = None) -> np.ndarray:
    """Crop the portrait window and resize it to the network input.

    ``offset_x`` is the left edge in source pixels. ``None`` centers the window.
    ``zoom`` of ``None`` uses the height fit. Zoom 1.0 fits the full width.
    A crop shorter than the frame is letterboxed so the video is not stretched.
    """

    height, width = frame.shape[:2]
    if zoom is None:
        zoom = frame_zoom(width, height)
    crop_w, crop_h, letterbox = crop_size(width, height, zoom)
    x, y = window_origin(width, height, crop_w, crop_h, x=offset_x)
    crop = frame[y : y + crop_h, x : x + crop_w]
    if not letterbox:
        return resize_rgb(crop, INPUT_W, INPUT_H)
    fitted_h = max(1, min(INPUT_H, int(round(INPUT_W * crop_h / crop_w))))
    fitted = resize_rgb(crop, INPUT_W, fitted_h)
    canvas = np.zeros((INPUT_H, INPUT_W, 3), dtype=np.uint8)
    top = max(0, (INPUT_H - fitted_h) // 2)
    canvas[top : top + fitted_h] = fitted
    return canvas


def preview_frame(frame: np.ndarray, offset_x: int | None = None, zoom: float | None = None) -> np.ndarray:
    """Return the portrait region the stream will send, at source resolution."""

    height, width = frame.shape[:2]
    if zoom is None:
        zoom = frame_zoom(width, height)
    crop_w, crop_h, letterbox = crop_size(width, height, zoom)
    x, y = window_origin(width, height, crop_w, crop_h, x=offset_x)
    crop = np.ascontiguousarray(frame[y : y + crop_h, x : x + crop_w])
    if not letterbox:
        return crop
    canvas_h = max(crop_h, int(round(crop_w * INPUT_H / INPUT_W)))
    canvas = np.zeros((canvas_h, crop_w, 3), dtype=np.uint8)
    top = max(0, (canvas_h - crop_h) // 2)
    canvas[top : top + crop_h] = crop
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
    """Decode display-oriented RGB frames at a fixed frame rate."""

    def __init__(self, path: Path, width: int, height: int, fps: float = FPS) -> None:
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        self._pool = [np.empty((height, width, 3), np.uint8) for _ in range(6)]
        self._free = list(self._pool)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vf",
                f"fps={fps:g}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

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
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="decode-prefetch", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                frame = self.stream.read()
                self.frames.put(frame)
                if frame is None:
                    break
        except BaseException as exc:  # noqa: BLE001 - propagate reader error to consumer
            self.error = exc
            self.frames.put(None)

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

        self.stream.close()
        self.thread.join(timeout=2)
