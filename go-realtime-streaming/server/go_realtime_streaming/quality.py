"""Adaptive JPEG quality from rolling size, send latency, and queue occupancy."""

from __future__ import annotations

import threading
from collections import deque

FPS = 24.0
MIN_VIDEO_MBPS = 1.0
MAX_VIDEO_MBPS = 120.0
TARGET_VIDEO_MBPS = 38.4
QUALITY_MAX = 40
JPEG_LIMIT = 100
QUALITY_MIN = 15
QUALITY_INIT = 35
WINDOW = 3
SEND_PRESSURE_MS = 10.0
SEND_HARD_MS = 40.0
SEND_EASY_MS = 5.0
SEND_WINDOW = 8
FRAME_MS = 1000 / FPS
# Probe for more capacity at roughly 1.7% per second at 24 FPS.
RECOVERY_PER_FRAME = 1.0007


def huffman_cooldown(encode_ms: float, cooldown: int) -> int:
    """Keep optimized Huffman tables unless one encode missed the whole frame.

    Default tables are about a fifth larger at the same pixels. A frame already
    waiting in the queue is not a reason to pay that for the next second.
    """

    if cooldown > 0:
        return cooldown - 1
    if encode_ms > 1000.0 / FPS:
        return int(FPS)
    return 0


class QualityController:
    """Pick the next JPEG quality from recent size, send latency, and queues."""

    def __init__(self, quality_min: int | None = None, quality_max: int = QUALITY_MAX,
                 video_mbps: float = TARGET_VIDEO_MBPS, *, initial: int = QUALITY_INIT) -> None:
        self.lock = threading.Lock()
        self.quality = initial
        self.set_limits(quality_min, quality_max, video_mbps)
        self.sizes: deque[int] = deque(maxlen=WINDOW)
        self.last_send_ms = 0.0
        self.recent_sends: deque[tuple[float, int]] = deque(maxlen=SEND_WINDOW)
        self.link_bytes = float("inf")

    def set_limits(self, quality_min: int | None, quality_max: int, video_mbps: float | None = None) -> None:
        """Apply quality and video bandwidth limits together before encoding the next frame."""

        with self.lock:
            if video_mbps is not None:
                self.video_mbps = max(MIN_VIDEO_MBPS, min(MAX_VIDEO_MBPS, video_mbps))
                self.target_bytes = self.video_mbps * 1_000_000 / (8 * FPS)
            self.quality_max = max(1, min(JPEG_LIMIT, int(quality_max)))
            floor = QUALITY_MIN if quality_min is None else int(quality_min)
            self.quality_min = max(1, min(self.quality_max, floor))
            self.quality = max(self.quality_min, min(self.quality_max, self.quality))

    def current(self) -> int:
        """Return the quality that the next encode should use."""

        with self.lock:
            return self.quality

    def after_encode(self, nbytes: int, encode_q: int = 0, send_q: int = 0) -> None:
        """Sample queues before enqueueing this JPEG, so only waiting work counts."""

        with self.lock:
            self.sizes.append(int(nbytes))
            # A short window and a tolerance around the target avoid chasing
            # old frame sizes as the JPEG quantization tables change.
            self.link_bytes *= RECOVERY_PER_FRAME
            ratio = self._rolling_bytes() / min(self.target_bytes, self.link_bytes)
            if self.last_send_ms > SEND_HARD_MS:
                return  # The send callback already applied the emergency reduction.
            if encode_q >= 2 or send_q >= 2:
                self.quality = max(self.quality_min, self.quality - 2)
            elif ratio > 1.02 or (send_q and self.last_send_ms > SEND_PRESSURE_MS):
                self.quality = max(self.quality_min, self.quality - 1)
            elif ratio < 0.98 and not (encode_q or send_q) and self.last_send_ms < SEND_EASY_MS:
                self.quality = min(self.quality_max, self.quality + 1)

    def after_send(self, send_ms: float, send_q: int, nbytes: int = 0) -> None:
        """React immediately to a stalled send, without repeating normal adjustments."""

        with self.lock:
            self.last_send_ms = float(send_ms)
            # Fast sendall calls can just mean TCP buffer space became available.
            # Estimate capacity only when sends occupy nearly the whole frame
            # interval over several packets. Leave 8% headroom for jitter.
            if nbytes:
                self.recent_sends.append((send_ms, nbytes))
                busy_ms = sum(ms for ms, _ in self.recent_sends)
                if len(self.recent_sends) == SEND_WINDOW and busy_ms > 0.86 * SEND_WINDOW * FRAME_MS:
                    total = sum(size for _, size in self.recent_sends)
                    estimate = 0.92 * total * FRAME_MS / busy_ms
                    self.link_bytes = min(self.link_bytes, estimate)
            if send_ms > SEND_HARD_MS or send_q >= 2:
                self.quality = max(self.quality_min, self.quality - 2)

    def effective_mbps(self) -> float:
        """Return the active video budget including any temporary congestion limit."""
        with self.lock:
            return min(self.target_bytes, self.link_bytes) * FPS * 8 / 1_000_000

    def rolling_bytes(self) -> float:
        """Return the mean JPEG size over the current window."""

        with self.lock:
            return self._rolling_bytes()

    def _rolling_bytes(self) -> float:
        if not self.sizes:
            return float(self.target_bytes)
        return sum(self.sizes) / len(self.sizes)
