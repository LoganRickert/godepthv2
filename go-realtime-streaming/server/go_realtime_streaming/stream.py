"""Connect to a waiting Go listener and stream one clip until it ends or stops."""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from go_realtime_streaming.audio import (
    DEFAULT_VOLUME_DB,
    AudioPipe,
    apply_gain,
    audio_chunk_late,
    audio_media_offset_ms,
)
from go_realtime_streaming.calibration import load_calibration, weave_uniforms
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.pipeline import StreamPipeline
from go_realtime_streaming.protocol import (
    AUDIO_CHUNK_MS,
    AUDIO_PORT,
    STATUS_PORT,
    TYPE_AUDIO,
    TYPE_VIDEO,
    VIDEO_PORT,
    encode_jpeg_420,
    pack_packet,
)
from go_realtime_streaming.quality import FPS, QualityController
from go_realtime_streaming.video import PacedStream, PrefetchStream, probe_video

StatsCallback = Callable[[dict], None]
FPS_AVERAGE_S = 5.0
LISTENER_READY_S = 10.0


class RateWindow:
    """Frames per second over the most recent window."""

    def __init__(self, window_s: float = FPS_AVERAGE_S) -> None:
        self.window_s = window_s
        self.samples: list[tuple[float, int]] = []

    def update(self, now: float, count: int) -> float:
        """Record a cumulative count and return the rate across the window."""

        if self.samples and count < self.samples[-1][1]:
            self.samples.clear()
        self.samples.append((now, count))
        cutoff = now - self.window_s
        while len(self.samples) >= 2 and self.samples[1][0] <= cutoff:
            self.samples.pop(0)
        start_t, start_count = self.samples[0]
        span = now - start_t
        if span <= 1e-6:
            return 0.0
        return max(0.0, (count - start_count) / span)


class StreamError(RuntimeError):
    """Raised when the streamer cannot connect or keep the session alive."""


@dataclass
class StreamOptions:
    """One clip and the controls that shape the live stream."""

    video: Path
    host: str
    calibration: Path | None = None
    offset_x: int | None = None
    focus: float | None = None
    depth: float = DEFAULT_DEPTH
    ease: float = DEFAULT_EASE
    volume_db: float = DEFAULT_VOLUME_DB
    zoom: float | None = None
    min_jpeg_quality: int | None = None
    loop: bool = False
    checkpoint: Path = field(default_factory=lambda: DEFAULT_CHECKPOINT)
    video_port: int = VIDEO_PORT
    audio_port: int = AUDIO_PORT
    status_port: int = STATUS_PORT
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def set_live(
        self,
        *,
        focus: float | None = None,
        depth: float | None = None,
        ease: float | None = None,
        volume_db: float | None = None,
        loop: bool | None = None,
        focus_set: bool = False,
        zoom: float | None = None,
        offset_x: int | None = None,
        offset_set: bool = False,
        min_jpeg_quality: int | None = None,
        quality_set: bool = False,
    ) -> None:
        """Update controls that apply without restarting ffmpeg."""

        with self._lock:
            if focus_set:
                self.focus = focus
            if depth is not None:
                self.depth = depth
            if ease is not None:
                self.ease = ease
            if volume_db is not None:
                self.volume_db = volume_db
            if loop is not None:
                self.loop = loop
            if zoom is not None:
                self.zoom = zoom
            if offset_set:
                self.offset_x = offset_x
            if quality_set:
                self.min_jpeg_quality = min_jpeg_quality

    def read_live(self) -> tuple[int | None, float | None, float, float, float, float | None]:
        """Return the crop, focus, depth, ease, volume, and zoom used for the next frame."""

        with self._lock:
            return self.offset_x, self.focus, self.depth, self.ease, self.volume_db, self.zoom

    def quality_floor(self) -> int | None:
        """Return the manual JPEG floor, or None when quality stays automatic."""

        with self._lock:
            return self.min_jpeg_quality

    def looping(self) -> bool:
        """Return whether the clip should restart when it reaches the end."""

        with self._lock:
            return self.loop


def empty_stats() -> dict:
    """Return a zeroed status snapshot for the idle strip."""

    return {
        "sender_fps": 0.0,
        "painted_fps": 0.0,
        "frames_sent": 0,
        "frames_skipped": 0,
        "frames_dropped": 0,
        "jpeg_quality": 0,
        "jpeg_bytes_mean": 0.0,
        "send_latency_ms": 0.0,
        "audio_packets": 0,
        "message": "",
    }


class Sender:
    """Send framed packets on one TCP connection."""

    def __init__(self, host: str, port: int, timeout: float = 8.0) -> None:
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as exc:
            raise StreamError(
                f"Could not connect to {host}:{port}. Start the Go listener and try again."
            ) from exc
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.lock = threading.Lock()
        self.send_ms: list[float] = []

    def send(self, kind: int, index: int, media_ms: int, payload: bytes) -> float:
        """Send one packet and return the send latency in milliseconds."""

        packet = pack_packet(kind, index, media_ms, payload)
        start = time.perf_counter()
        with self.lock:
            self.sock.sendall(packet)
        elapsed = (time.perf_counter() - start) * 1000.0
        self.send_ms.append(elapsed)
        return elapsed

    def close(self) -> None:
        """Send an end packet when possible and close the socket."""

        try:
            self.send(3, 0, 0, b"")
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        try:
            self.sock.settimeout(0.2)
            while self.sock.recv(4096):
                pass
        except OSError:
            pass
        self.sock.close()


def listener_ready(status: dict) -> bool:
    """Return whether the Go has finished the previous stream and can accept the next one."""

    if not status or status.get("streaming"):
        return False
    return bool(status.get("waiting") or status.get("holding"))


def wait_for_listener(
    host: str,
    stop: threading.Event,
    on_stats: StatsCallback | None = None,
    timeout: float = LISTENER_READY_S,
) -> None:
    """Wait until the Go is holding or waiting, so a new clip does not pile up unread."""

    deadline = time.perf_counter() + timeout
    saw_status = False
    while time.perf_counter() < deadline:
        if stop.is_set():
            return
        status = read_receiver_status(host)
        if status:
            saw_status = True
            if listener_ready(status):
                return
        if on_stats is not None:
            stats = empty_stats()
            stats["message"] = "waiting for the Go"
            on_stats(stats)
        time.sleep(0.1)
    if not saw_status:
        return
    raise StreamError("The Go is still finishing the previous stream.")


class StatusPoller:
    """Keep the latest Go status snapshot on a background thread."""

    def __init__(self, host: str, port: int = STATUS_PORT, interval_s: float = 0.25) -> None:
        self.host = host
        self.port = port
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="status-poll", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            payload = read_receiver_status(self.host, self.port)
            with self._lock:
                self._latest = payload
            self._stop.wait(self.interval_s)

    def snapshot(self) -> dict:
        """Return the most recently received status payload."""

        with self._lock:
            return dict(self._latest)

    def close(self) -> None:
        """Stop the poller thread."""

        self._stop.set()
        self._thread.join(timeout=1)


def read_receiver_status(host: str, port: int = STATUS_PORT, timeout: float = 0.4) -> dict:
    """Ask the Go listener for painted FPS and audio packet counts."""

    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            chunks = bytearray()
            while b"\n" not in chunks:
                piece = sock.recv(4096)
                if not piece:
                    break
                chunks.extend(piece)
                if len(chunks) > 65536:
                    break
    except OSError:
        return {}
    text = chunks.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    try:
        payload = json.loads(text.splitlines()[0])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def stream_clip(
    options: StreamOptions,
    stop: threading.Event | None = None,
    on_stats: StatsCallback | None = None,
) -> dict:
    """Stream one clip to a waiting Go listener.

    The streamer opens the video and audio TCP ports only. It does not use SSH.
    """

    stop = stop or threading.Event()
    video_path = Path(options.video)
    if not video_path.is_file():
        raise StreamError(f"video file not found: {video_path}")
    checkpoint = Path(options.checkpoint)
    if not checkpoint.is_file():
        raise StreamError(f"checkpoint not found: {checkpoint}")

    info = probe_video(video_path)
    uniforms = weave_uniforms(load_calibration(options.calibration))
    wait_for_listener(options.host, stop, on_stats)
    if stop.is_set():
        stats = empty_stats()
        stats["message"] = "stopped"
        return stats
    sender = Sender(options.host, options.video_port)
    try:
        audio_sender = Sender(options.host, options.audio_port)
    except StreamError:
        sender.close()
        raise
    try:
        pipeline = StreamPipeline(
            checkpoint,
            uniforms,
            offset_x=options.offset_x,
            focus=options.focus,
            depth=options.depth,
            ease=options.ease,
            zoom=options.zoom,
        )
    except Exception:
        sender.close()
        audio_sender.close()
        raise
    stats = empty_stats()
    jpeg_sizes: list[int] = []
    send_samples: list[float] = []
    controller = QualityController(options.min_jpeg_quality)
    stream = None
    audio = None
    encode_q: queue.Queue = queue.Queue(maxsize=2)
    send_q: queue.Queue = queue.Queue(maxsize=2)
    halt = object()
    stop_audio = threading.Event()
    audio_error = {"text": ""}

    clock = [time.perf_counter()]

    def audio_loop() -> None:
        index = 0
        origin = clock[0]
        offset_ms = audio_media_offset_ms(float(info.get("start_s") or 0.0), float(getattr(audio, "start_s", 0.0) or 0.0))
        try:
            while not stop_audio.is_set() and not stop.is_set():
                blob = audio.read()
                if blob is None:
                    break
                media_ms = int(index * AUDIO_CHUNK_MS) + offset_ms
                if media_ms < 0:
                    index += 1
                    continue
                due = media_ms / 1000.0
                now = time.perf_counter() - origin
                if audio_chunk_late(media_ms, now * 1000.0):
                    index += 1
                    continue
                delay = due - now
                if delay > 0:
                    time.sleep(delay)
                assert audio_sender is not None
                _offset_x, _focus, _depth, _ease, volume_db, _zoom = options.read_live()
                audio_sender.send(TYPE_AUDIO, index, media_ms, apply_gain(blob, volume_db))
                stats["audio_packets"] += 1
                index += 1
        except Exception as exc:  # noqa: BLE001 - the caller reports the audio error
            if not stop_audio.is_set():
                audio_error["text"] = str(exc)

    def encode_worker() -> None:
        while True:
            item = encode_q.get()
            if item is halt:
                send_q.put(halt)
                break
            index, media_ms, woven = item
            try:
                controller.set_min(options.quality_floor())
                quality_value = controller.current()
                blob = encode_jpeg_420(woven, quality_value)
                jpeg_sizes.append(len(blob))
                controller.after_encode(len(blob))
                try:
                    send_q.put_nowait((index, media_ms, blob))
                except queue.Full:
                    stats["frames_dropped"] += 1
                controller.note_queues(encode_q.qsize(), send_q.qsize())
            finally:
                pipeline.release_woven(woven)

    def send_worker() -> None:
        while True:
            item = send_q.get()
            if item is halt:
                break
            index, media_ms, blob = item
            assert sender is not None
            send_ms = sender.send(TYPE_VIDEO, index, media_ms, blob)
            send_samples.append(send_ms)
            stats["frames_sent"] += 1
            controller.after_send(send_ms, send_q.qsize())

    encoder = None
    sender_thread = None
    audio_thread = None
    status_poller = None
    wall_start = time.perf_counter()
    sender_rate = RateWindow()
    painted_rate = RateWindow()
    status_poller = StatusPoller(options.host, options.status_port)

    def publish(message: str = "") -> None:
        now = time.perf_counter()
        receiver = status_poller.snapshot()
        stats["sender_fps"] = sender_rate.update(now, int(stats["frames_sent"]))
        painted = receiver.get("painted")
        if painted is not None:
            stats["painted_fps"] = painted_rate.update(now, int(painted))
        stats["jpeg_quality"] = controller.current()
        stats["jpeg_bytes_mean"] = (sum(jpeg_sizes) / len(jpeg_sizes)) if jpeg_sizes else 0.0
        stats["send_latency_ms"] = (sum(send_samples) / len(send_samples)) if send_samples else 0.0
        if receiver.get("audio_packets") is not None:
            stats["receiver_audio_packets"] = int(receiver.get("audio_packets") or 0)
        if audio_error["text"]:
            stats["audio_error"] = audio_error["text"]
        if message:
            stats["message"] = message
        if on_stats is not None:
            on_stats(dict(stats))

    try:
        encoder = threading.Thread(target=encode_worker, name="jpeg-encode", daemon=True)
        sender_thread = threading.Thread(target=send_worker, name="jpeg-send", daemon=True)
        encoder.start()
        sender_thread.start()
        frame_index = 0
        last_stats = 0.0
        publish("streaming")
        while not stop.is_set():
            stream = PrefetchStream(PacedStream(video_path, int(info["width"]), int(info["height"]), FPS))
            audio = AudioPipe(video_path)
            if audio.error:
                audio_error["text"] = audio.error
            stop_audio.clear()
            clock[0] = time.perf_counter()
            audio_thread = threading.Thread(target=audio_loop, name="audio-send", daemon=True)
            audio_thread.start()
            loop_index = 0
            while not stop.is_set():
                frame = stream.read()
                if frame is None:
                    break
                try:
                    media_s = loop_index / FPS
                    now = time.perf_counter() - clock[0]
                    if now < media_s:
                        time.sleep(media_s - now)
                        now = time.perf_counter() - clock[0]
                    if now > media_s + (1.0 / FPS):
                        stats["frames_skipped"] += 1
                        frame_index += 1
                        loop_index += 1
                        continue
                    offset_x, focus, depth, ease, _volume_db, zoom = options.read_live()
                    pipeline.set_controls(offset_x=offset_x, focus=focus, depth=depth, ease=ease, zoom=zoom)
                    woven = pipeline.render(frame)
                    try:
                        encode_q.put_nowait((frame_index, int(media_s * 1000), woven))
                    except queue.Full:
                        pipeline.release_woven(woven)
                        stats["frames_dropped"] += 1
                    controller.note_queues(encode_q.qsize(), send_q.qsize())
                    elapsed = time.perf_counter() - wall_start
                    if elapsed - last_stats >= 0.25:
                        publish("streaming")
                        last_stats = elapsed
                    frame_index += 1
                    loop_index += 1
                finally:
                    stream.release(frame)
            stop_audio.set()
            if stream is not None:
                stream.close()
                stream = None
            if audio is not None:
                audio.close()
                audio = None
            if audio_thread is not None:
                audio_thread.join(timeout=2)
                audio_thread = None
            if stop.is_set() or not options.looping():
                break
        try:
            encode_q.put(halt, timeout=2)
        except queue.Full:
            pass
        if encoder is not None:
            encoder.join(timeout=2)
        if sender_thread is not None:
            sender_thread.join(timeout=2)
        if audio_thread is not None:
            audio_thread.join(timeout=2)
        stats["wall_s"] = time.perf_counter() - wall_start
        if stop.is_set():
            publish("stopped")
        else:
            publish("finished")
    finally:
        stop_audio.set()
        if stream is not None:
            stream.close()
        if audio is not None:
            audio.close()
        sender.close()
        audio_sender.close()
        pipeline.close()
        if status_poller is not None:
            status_poller.close()
    if audio_error["text"]:
        stats["audio_error"] = audio_error["text"]
    return stats
