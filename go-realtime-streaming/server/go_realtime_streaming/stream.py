"""Connect to a waiting Go listener and stream one clip until it ends or stops."""

from __future__ import annotations

import json
import queue
import select
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cast import CastSession

from go_realtime_streaming import lenticular
from go_realtime_streaming.audio import (
    DEFAULT_VOLUME_DB,
    AudioPipe,
    apply_gain,
    audio_chunk_late,
    audio_media_offset_ms,
)
from go_realtime_streaming.calibration import load_calibration, weave_uniforms
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE
from go_realtime_streaming.hybrid import MODE_SKIP, HybridState
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.pipeline import StreamPipeline, default_async_readback
from go_realtime_streaming.protocol import (
    AUDIO_CHUNK_MS,
    AUDIO_PORT,
    STATUS_PORT,
    ROW_SHIFTS,
    TYPE_ALIGNED,
    TYPE_AUDIO,
    TYPE_VIDEO,
    VIDEO_PORT,
    encode_jpeg_420,
    pack_packet,
    transmission_frame,
)
from go_realtime_streaming.quality import (
    FPS,
    QUALITY_MAX,
    TARGET_VIDEO_MBPS,
    QualityController,
    huffman_cooldown,
)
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

    video: Path | None  # None selects live browser capture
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
    async_readback: bool = field(default_factory=default_async_readback)
    jpeg_mode: str = "standard"
    max_jpeg_quality: int = QUALITY_MAX
    video_mbps: float = TARGET_VIDEO_MBPS
    source_percent: int = 100
    transmission_percent: int = 100
    cast_session: CastSession | None = None
    on_navigation: Callable[[str], None] | None = None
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
        max_jpeg_quality: int | None = None,
        video_mbps: float | None = None,
        source_percent: int | None = None,
        transmission_percent: int | None = None,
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
            if source_percent is not None:
                self.source_percent = source_percent
            if transmission_percent is not None:
                self.transmission_percent = transmission_percent
            if video_mbps is not None:
                self.video_mbps = video_mbps
            if max_jpeg_quality is not None:
                self.max_jpeg_quality = max_jpeg_quality
            if quality_set:
                self.min_jpeg_quality = min_jpeg_quality

    def read_live(self) -> tuple[int | None, float | None, float, float, float, float | None]:
        """Return the crop, focus, depth, ease, volume, and zoom used for the next frame."""

        with self._lock:
            return self.offset_x, self.focus, self.depth, self.ease, self.volume_db, self.zoom

    def resolutions(self) -> tuple[int, int]:
        with self._lock:
            return self.source_percent, self.transmission_percent

    def quality_limits(self) -> tuple[int | None, int, float]:
        with self._lock:
            return self.min_jpeg_quality, self.max_jpeg_quality, self.video_mbps

    def quality_floor(self) -> int | None:
        """Return the manual JPEG floor, or None when quality stays automatic."""

        with self._lock:
            return self.min_jpeg_quality

    def looping(self) -> bool:
        """Return whether the clip should restart when it reaches the end."""

        with self._lock:
            return self.loop


RECEIVER_KEYS = (
    "received_fps", "decoded_fps", "painted_fps", "decode_ms", "paint_ms",
    "pending", "late_frames", "received", "decoded", "painted",
)
STAGE_KEYS = ("read_ms", "crop_ms", "depth_ms", "views_ms", "weave_ms", "jpeg_ms")


def empty_stats() -> dict:
    """Return a zeroed status snapshot for the idle strip."""

    return {
        **dict.fromkeys(STAGE_KEYS, 0.0),
        "encode_queue": 0,
        "send_queue": 0,
        "sender_fps": 0.0,
        "painted_fps": 0.0,
        "frames_sent": 0,
        "video_sent_mbps": 0.0,
        "frames_skipped": 0,
        "frames_dropped": 0,
        "jpeg_quality": 0,
        "jpeg_bytes_mean": 0.0,
        "send_latency_ms": 0.0,
        "audio_packets": 0,
        "hybrid_mode": 0,
        "changed_tiles": 0,
        "message": "",
    }


BUTTON_COMMANDS = dict(zip(b"TPSNB", ("toggle", "play", "pause", "next", "previous")))


class PlaybackClock:
    """Freeze the shared local audio and video timeline during a pause."""

    def __init__(self):
        self.lock = threading.Lock()
        self.paused_at = None
        self.origin = time.perf_counter()

    def reset(self):
        with self.lock:
            self.origin = self.paused_at if self.paused_at is not None else time.perf_counter()

    def control(self, command):
        with self.lock:
            now = time.perf_counter()
            if self.paused_at is None and command in ("toggle", "pause"):
                self.paused_at = now
            elif self.paused_at is not None and command in ("toggle", "play"):
                self.origin += now - self.paused_at
                self.paused_at = None

    def elapsed(self, stop, cancel=None):
        while not stop.is_set() and not (cancel and cancel.is_set()):
            with self.lock:
                if self.paused_at is None:
                    return time.perf_counter() - self.origin
            stop.wait(0.02)
        return None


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
        self._end_controls = threading.Event()
        self._controls = None

    def listen_controls(self, callback):
        """Receive button presses even when the browser has paused frame delivery."""
        def listen():
            try:
                while not self._end_controls.is_set():
                    if not select.select([self.sock], [], [], 0.1)[0]:
                        continue
                    data = self.sock.recv(64)
                    if not data:
                        return
                    for code in data:
                        if code in BUTTON_COMMANDS:
                            callback(BUTTON_COMMANDS[code])
            except OSError:
                return

        self._controls = threading.Thread(target=listen, name="go-buttons", daemon=True)
        self._controls.start()

    def send(self, kind: int, index: int, media_ms: int, payload: bytes, flags: int = 0) -> float:
        """Send one packet and return the send latency in milliseconds."""

        packet = pack_packet(kind, index, media_ms, payload, flags)
        start = time.perf_counter()
        with self.lock:
            self.sock.sendall(packet)
        elapsed = (time.perf_counter() - start) * 1000.0
        return elapsed

    def close(self) -> None:
        """Send an end packet when possible and close the socket."""

        self._end_controls.set()
        if self._controls:
            self._controls.join(timeout=0.5)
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
    port: int = STATUS_PORT,
) -> dict:
    """Wait until the Go is holding or waiting, so a new clip does not pile up unread."""

    deadline = time.perf_counter() + timeout
    saw_status = False
    while time.perf_counter() < deadline:
        if stop.is_set():
            return
        status = read_receiver_status(host, port)
        if status:
            saw_status = True
            if listener_ready(status):
                return status
        if on_stats is not None:
            stats = empty_stats()
            stats["message"] = "waiting for the Go"
            on_stats(stats)
        time.sleep(0.1)
    if not saw_status or stop.is_set():
        return {}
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
    """Stream a file or a local browser tab to a waiting Go listener."""

    stop = stop or threading.Event()
    live = options.video is None
    if live and options.cast_session is None:
        raise StreamError("No browser session connected.")
    video_path = None if live else Path(options.video)
    if not live and not video_path.is_file():
        raise StreamError(f"video file not found: {video_path}")
    checkpoint = Path(options.checkpoint)
    if not checkpoint.is_file():
        raise StreamError(f"checkpoint not found: {checkpoint}")

    info = {} if live else probe_video(video_path)
    uniforms = weave_uniforms(load_calibration(options.calibration))
    if options.jpeg_mode not in lenticular.MODES:
        raise StreamError("Unknown JPEG mode")
    aligned = options.jpeg_mode in ("aligned", "lenticular")
    custom = options.jpeg_mode in ("tables", "lenticular")
    hybrid = options.jpeg_mode == "hybrid"
    full_panel = options.transmission_percent == 100 and tuple(uniforms["screenSize"]) == (1440, 2560)
    if aligned and not full_panel:
        raise StreamError("RGB alignment requires a full 1440 x 2560 transmission.")
    if hybrid and not full_panel:
        raise StreamError("Hybrid tiles require a full 1440 x 2560 transmission.")
    status = wait_for_listener(options.host, stop, on_stats, port=options.status_port)
    if aligned and not stop.is_set() and status.get("aligned_v1") is not True:
        raise StreamError("Update and restart the Go listener for alignment, or select Custom tables only.")
    hybrid_ready = hybrid and status.get("hybrid_v1") is True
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
            async_readback=options.async_readback,
        )
    except Exception:
        sender.close()
        audio_sender.close()
        raise
    try:
        offsets = lenticular.alignment_rows(pipeline.weaver) if aligned else (0, 0)
    except Exception:
        pipeline.close()
        sender.close()
        audio_sender.close()
        raise
    prefix = ROW_SHIFTS.pack(*offsets) if offsets != (0, 0) else b""
    kind = TYPE_ALIGNED if prefix else TYPE_VIDEO
    stats = empty_stats()
    stats["jpeg_mode"] = options.jpeg_mode
    stats["row_offsets"] = offsets
    # Each series has one writer. Snapshot worker-owned deques before averaging.
    samples = {key: deque(maxlen=int(FPS * FPS_AVERAGE_S))
               for key in (*STAGE_KEYS, "jpeg_bytes_mean", "send_latency_ms")}
    pending = deque()

    def limits():
        floor, ceiling, mbps = options.quality_limits()
        # The custom table's quality scale needs room below the standard floor.
        return (1 if custom and floor is None else floor), ceiling, mbps

    initial_limits = limits()
    if custom:
        # Conservative first-frame estimate from the depth sweep, before
        # the rolling controller has any frame sizes to work with.
        start_quality = min(35, round(initial_limits[2] / 1.6))
        controller = QualityController(*initial_limits, initial=start_quality)
    else:
        controller = QualityController(*initial_limits)
    encode_errors = []
    stream = None
    audio = None
    encode_q: queue.Queue = queue.Queue(maxsize=2)
    send_q: queue.Queue = queue.Queue(maxsize=2)
    halt = object()
    stop_audio = threading.Event()
    audio_error = {"text": ""}

    clock = PlaybackClock()

    def handle_button(command):
        if stop.is_set():
            return
        if live:
            options.cast_session.control(command)
        elif command in ("next", "previous"):
            if options.on_navigation:
                options.on_navigation(command)
        else:
            clock.control(command)

    def enqueue(woven) -> None:
        if woven is None:
            return
        index, media_ms, transmission = pending.popleft()
        try:
            encode_q.put_nowait((index, media_ms, woven, transmission))
        except queue.Full:
            pipeline.release_woven(woven)
            stats["frames_dropped"] += 1

    def audio_loop() -> None:
        index = 0
        offset_ms = audio_media_offset_ms(float(info.get("start_s") or 0.0), float(getattr(audio, "start_s", 0.0) or 0.0))
        try:
            while not stop_audio.is_set() and not stop.is_set():
                blob = options.cast_session.take(options.cast_session.audio) if live else audio.read()
                if blob is None:
                    break
                now = clock.elapsed(stop, stop_audio)
                if now is None:
                    break
                media_ms = (int(now * 1000) if live
                            else int(index * AUDIO_CHUNK_MS) + offset_ms)
                if media_ms < 0:
                    index += 1
                    continue
                due = media_ms / 1000.0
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

    hybrid_state = HybridState() if hybrid_ready else None

    def encode_worker() -> None:
        cooldown = 0
        while True:
            item = encode_q.get()
            if item is halt:
                send_q.put(halt)
                break
            index, media_ms, woven, transmission = item
            try:
                controller.set_limits(*limits())
                quality_value = controller.current()
                started = time.perf_counter()
                image = transmission_frame(woven, transmission)
                optimize = cooldown == 0
                if hybrid_state is not None:
                    flags, blob, changed = hybrid_state.build(image, quality_value, optimize)
                    stats["hybrid_mode"] = flags
                    stats["changed_tiles"] = changed
                elif custom:
                    flags = 0
                    blob = lenticular.encode(image, quality_value, offsets, optimize=optimize)
                else:
                    flags = 0
                    blob = encode_jpeg_420(
                        lenticular.shift_bgr(image, offsets),
                        quality_value,
                        optimize=optimize,
                    )
                encode_ms = (time.perf_counter() - started) * 1000
                samples["jpeg_ms"].append(encode_ms)
                cooldown = huffman_cooldown(encode_ms, cooldown)
                if flags != MODE_SKIP:
                    samples["jpeg_bytes_mean"].append(len(blob))
                    controller.after_encode(len(blob), encode_q.qsize(), send_q.qsize())
                try:
                    send_q.put_nowait((index, media_ms, blob, flags))
                except queue.Full:
                    stats["frames_dropped"] += 1
            except Exception as exc:
                encode_errors.append(str(exc))
                stop.set()
            finally:
                pipeline.release_woven(woven)

    video_bytes_sent = 0

    def send_worker() -> None:
        nonlocal video_bytes_sent
        while True:
            item = send_q.get()
            if item is halt:
                break
            index, media_ms, blob, flags = item
            assert sender is not None
            send_ms = sender.send(kind, index, media_ms, prefix + blob, flags)
            samples["send_latency_ms"].append(send_ms)
            stats["frames_sent"] += 1
            video_bytes_sent += len(blob)
            controller.after_send(send_ms, send_q.qsize(), len(blob))

    encoder = None
    sender_thread = None
    audio_thread = None
    status_poller = None
    wall_start = time.perf_counter()
    sender_rate = RateWindow()
    byte_rate = RateWindow()
    painted_rate = RateWindow()
    status_poller = StatusPoller(options.host, options.status_port)

    def publish(message: str = "") -> None:
        now = time.perf_counter()
        receiver = status_poller.snapshot()
        stats["sender_fps"] = sender_rate.update(now, int(stats["frames_sent"]))
        painted = receiver.get("painted")
        if "decoded_fps" in receiver:
            stats.update({key: receiver[key] for key in RECEIVER_KEYS if key in receiver})
            stats["paint_gap"] = receiver["received"] - receiver["painted"]
        elif painted is not None:
            stats["painted_fps"] = painted_rate.update(now, int(painted))
        stats["jpeg_quality"] = controller.current()
        stats["video_sent_mbps"] = byte_rate.update(now, video_bytes_sent) * 8 / 1_000_000
        stats["video_budget_mbps"] = controller.effective_mbps()
        stats["video_target_mbps"] = controller.video_mbps
        stats["video_demand_mbps"] = controller.rolling_bytes() * FPS * 8 / 1_000_000 if samples["jpeg_ms"] else 0.0
        for key, values in samples.items():
            snapshot = tuple(values)
            stats[key] = sum(snapshot) / len(snapshot) if snapshot else 0.0
        stats["encode_queue"] = encode_q.qsize()
        stats["send_queue"] = send_q.qsize()
        if receiver.get("audio_packets") is not None:
            stats["receiver_audio_packets"] = int(receiver.get("audio_packets") or 0)
        if audio_error["text"]:
            stats["audio_error"] = audio_error["text"]
        if message:
            stats["message"] = message
        if on_stats is not None:
            on_stats(dict(stats))

    try:
        sender.listen_controls(handle_button)
        encoder = threading.Thread(target=encode_worker, name="jpeg-encode", daemon=True)
        sender_thread = threading.Thread(target=send_worker, name="jpeg-send", daemon=True)
        encoder.start()
        sender_thread.start()
        frame_index = 0
        last_stats = 0.0
        publish("streaming")
        while not stop.is_set():
            if live:
                stream = options.cast_session
            else:
                stream = PrefetchStream(PacedStream(video_path, int(info["width"]), int(info["height"]), FPS))
                audio = AudioPipe(video_path)
                if audio.error:
                    audio_error["text"] = audio.error
            stop_audio.clear()
            clock.reset()
            audio_thread = threading.Thread(target=audio_loop, name="audio-send", daemon=True)
            audio_thread.start()
            loop_index = 0
            while not stop.is_set():
                started = time.perf_counter()
                frame = stream.read()
                samples["read_ms"].append((time.perf_counter() - started) * 1000)
                if frame is None:
                    break
                try:
                    now = clock.elapsed(stop)
                    if now is None:
                        break
                    if live:
                        size = (frame.shape[1], frame.shape[0])
                        if stats.get("cast_size") != size:
                            # Never apply pixel offsets from a previous resolution.
                            options.set_live(offset_x=None, offset_set=True)
                            stats["cast_size"] = size
                            publish("streaming")
                    media_s = now if live else loop_index / FPS
                    if now < media_s:
                        time.sleep(media_s - now)
                        now = clock.elapsed(stop)
                        if now is None:
                            break
                    if now > media_s + (1.0 / FPS):
                        stats["frames_skipped"] += 1
                        if hybrid_state is not None:
                            hybrid_state.request_refresh()
                        frame_index += 1
                        loop_index += 1
                        continue
                    offset_x, focus, depth, ease, _volume_db, zoom = options.read_live()
                    source, transmission = options.resolutions()
                    if aligned or hybrid:
                        transmission = 100
                    pipeline.set_controls(offset_x=offset_x, focus=focus, depth=depth, ease=ease,
                                          zoom=zoom, source_percent=source)
                    woven = pipeline.render(frame)
                    for key, value in pipeline.timings.items():
                        samples[key].append(value)
                    pending.append((frame_index, int(media_s * 1000), transmission))
                    enqueue(woven)
                    elapsed = time.perf_counter() - wall_start
                    if elapsed - last_stats >= 0.25:
                        publish("streaming")
                        last_stats = elapsed
                    frame_index += 1
                    loop_index += 1
                finally:
                    stream.release(frame)
            if pending and not stop.is_set():
                enqueue(pipeline.weaver.drain())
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
            if live or stop.is_set() or not options.looping():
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
        if encode_errors:
            raise StreamError("JPEG encoding failed: " + encode_errors[0])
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
