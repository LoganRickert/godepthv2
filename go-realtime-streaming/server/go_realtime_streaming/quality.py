"""Adaptive JPEG quality from rolling size, send latency, and queue occupancy."""

from __future__ import annotations

import threading
from collections import deque

FPS = 24.0
NETWORK_CEILING_MBPS = 45.4
AUDIO_MBPS = 1.54
TARGET_VIDEO_MBPS = 38.4
TARGET_JPEG_BYTES = 200_000
QUALITY_MAX = 40
QUALITY_MIN = 15
QUALITY_INIT = 35
WINDOW = 12
SEND_PRESSURE_MS = 10.0
SEND_HARD_MS = 40.0
SEND_EASY_MS = 5.0


class QualityController:
    """Pick the next JPEG quality from recent size, send latency, and queues."""

    def __init__(self, quality_min: int | None = None) -> None:
        self.lock = threading.Lock()
        self.quality_min = self._floor(quality_min)
        self.quality = max(self.quality_min, min(QUALITY_MAX, QUALITY_INIT))
        self.sizes: deque[int] = deque(maxlen=WINDOW)
        self.last_send_ms = 0.0
        self.encode_q = 0
        self.send_q = 0

    @staticmethod
    def _floor(quality_min: int | None) -> int:
        if quality_min is None:
            return QUALITY_MIN
        return max(1, min(QUALITY_MAX, int(quality_min)))

    def set_min(self, quality_min: int | None) -> None:
        """Raise or restore the lowest quality the controller may choose."""

        with self.lock:
            self.quality_min = self._floor(quality_min)
            self.quality = max(self.quality_min, min(QUALITY_MAX, self.quality))

    def current(self) -> int:
        """Return the quality that the next encode should use."""

        with self.lock:
            return self.quality

    def note_queues(self, encode_q: int, send_q: int) -> None:
        """Record the current encode and send queue depths."""

        with self.lock:
            self.encode_q = encode_q
            self.send_q = send_q

    def after_encode(self, nbytes: int) -> int:
        """Record one JPEG size and return the quality that produced it."""

        with self.lock:
            self.sizes.append(int(nbytes))
            used = self.quality
            self._adjust()
            return used

    def after_send(self, send_ms: float, send_q: int) -> None:
        """Record one send latency and update quality from the new pressure."""

        with self.lock:
            self.last_send_ms = float(send_ms)
            self.send_q = send_q
            self._adjust()

    def rolling_bytes(self) -> float:
        """Return the mean JPEG size over the current window."""

        with self.lock:
            return self._rolling_bytes()

    def _rolling_bytes(self) -> float:
        if not self.sizes:
            return float(TARGET_JPEG_BYTES)
        return sum(self.sizes) / len(self.sizes)

    def _adjust(self) -> None:
        rolling = self._rolling_bytes()
        video_mbps = rolling * FPS * 8.0 / 1_000_000.0
        size_hot = rolling > TARGET_JPEG_BYTES
        bandwidth_hot = video_mbps > TARGET_VIDEO_MBPS
        send_hot = self.last_send_ms > SEND_PRESSURE_MS
        queue_hot = self.encode_q >= 1 or self.send_q >= 1
        hard = self.last_send_ms > SEND_HARD_MS or self.encode_q >= 2 or self.send_q >= 2
        easy = (
            rolling <= TARGET_JPEG_BYTES
            and video_mbps <= TARGET_VIDEO_MBPS
            and self.last_send_ms < SEND_EASY_MS
            and self.encode_q == 0
            and self.send_q == 0
        )
        if hard:
            self.quality = max(self.quality_min, self.quality - 2)
        elif (size_hot or bandwidth_hot) and (send_hot or queue_hot):
            self.quality = max(self.quality_min, self.quality - 1)
        elif send_hot and queue_hot:
            self.quality = max(self.quality_min, self.quality - 1)
        elif easy:
            self.quality = min(QUALITY_MAX, self.quality + 1)
