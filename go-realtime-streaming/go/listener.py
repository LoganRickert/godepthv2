#!/usr/bin/python3
"""Waiting Looking Glass Go listener for realtime JPEG and audio streams.

The process binds the video, audio, and status ports and waits. It stops the
stock player only after a video client connects. When the stream ends, the
client disconnects, or a stop signal arrives, it keeps the last frame and the
stock player stopped for a short hold. A new connection during that hold starts
the next clip on the same panel. If the hold expires, or a stop signal arrives,
it restores the stock player. After that it keeps waiting until the process is
stopped.
"""

from __future__ import annotations

import json
import multiprocessing
import queue
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

import display
import reconstruct
from protocol import ROW_SHIFTS, TYPE_ALIGNED, TYPE_AUDIO, TYPE_END, TYPE_VIDEO, recv_packet

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.json"
AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_BUFFER_US = 200000
AUDIO_PERIOD_US = 40000
AUDIO_START_US = AUDIO_BUFFER_US
AUDIO_CHUNK_MS = 40
AUDIO_LATENCY_MS = AUDIO_BUFFER_US // 1000
AUDIO_PREROLL_MS = AUDIO_LATENCY_MS
AUDIO_SLACK_MS = AUDIO_CHUNK_MS
AUDIO_LOOP_AHEAD_MS = 500
HOLD_SECONDS = 30.0
WORKERS = display.WORKERS
SLOTS = display.SLOTS
BGRX_BYTES = display.BGRX_BYTES

STOP = threading.Event()
STATUS_LOCK = threading.Lock()
PLAYBACK_LOCK = threading.Lock()
PLAYBACK_MS = -1
STATUS = {
    "aligned_v1": display.PAINT_ALIGNED is not None,
    "hybrid_v1": display.SCATTER_TILES is not None and display.PAINT_RESIDUAL is not None,
    "waiting": True,
    "streaming": False,
    "painted": 0,
    "painted_fps": 0.0,
    "received": 0,
    "audio_packets": 0,
    "message": "waiting",
    "holding": False,
    "hold_remaining_s": 0.0,
}


def hold_remaining(deadline: float, now: float) -> float:
    """Seconds left before the stock player is restored."""

    if deadline <= 0:
        return 0.0
    return max(0.0, deadline - now)


def card_ids() -> dict[int, str]:
    """Return ALSA card indexes and their ids from ``/proc/asound``."""

    found: dict[int, str] = {}
    root = Path("/proc/asound")
    if not root.is_dir():
        return found
    for path in sorted(root.glob("card[0-9]*")):
        suffix = path.name[4:] if path.name.startswith("card") else ""
        if not suffix.isdigit():
            continue
        try:
            found[int(suffix)] = (path / "id").read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return found


USB_CARD_ID = "Device"
HEADPHONE_CARD_ID = "ahubhdmi"


def choose_audio_device(cards: dict[int, str], configured: str) -> str:
    """Prefer the USB 3.5 mm adapter, then the HDMI headphone output.

    The USB adapter's card id is ``Device``. Card numbers move, so the adapter
    is selected by that id. When it is unplugged, playback uses ``ahubhdmi``.
    """

    names = set(cards.values())
    if USB_CARD_ID in names:
        return f"hw:{USB_CARD_ID},0"
    if HEADPHONE_CARD_ID in names:
        return f"hw:{HEADPHONE_CARD_ID},0"
    return (configured or f"hw:{HEADPHONE_CARD_ID},0").strip()


def resolve_audio_device(configured: str) -> str:
    """Choose the live playback card."""

    return choose_audio_device(card_ids(), configured)


def load_config() -> dict:
    """Read listen ports and the audio device from ``config.json``."""

    payload = {
        "bind": "0.0.0.0",
        "video_port": 8766,
        "audio_port": 8767,
        "status_port": 8768,
        "audio_device": "",
    }
    if CONFIG_PATH.is_file():
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            payload.update(loaded)
    return payload


def set_status(**fields) -> None:
    """Update the status snapshot served on the status port."""

    with STATUS_LOCK:
        STATUS.update(fields)


def status_snapshot() -> dict:
    """Return a copy of the current status snapshot."""

    with STATUS_LOCK:
        return dict(STATUS)


def stop_player() -> None:
    """Stop the stock player if systemd is available."""

    subprocess.run(["systemctl", "stop", "odradeck"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def restore_player() -> None:
    """Start the stock player if systemd is available."""

    subprocess.run(["systemctl", "start", "odradeck"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# The Go's hardware service sends these commands to the stock player.
# Only media controls are relayed, on the reverse side of the video socket.
BUTTONS = {b"PLPA": b"T", b"PLAY": b"P", b"PAUS": b"S", b"NEXT": b"N", b"PREV": b"B"}


def relay_buttons(conn, done, path=Path("/tmp/odradecksock")):
    """Stand in for the stopped stock player for one streaming session."""
    if not hasattr(socket, "AF_UNIX"):
        return
    owned = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as controls:
            if path.is_socket():
                # An unclean stock player shutdown can leave a stale socket.
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
                    try:
                        probe.connect(str(path))
                    except ConnectionRefusedError:
                        path.unlink()
                    else:
                        return
            controls.bind(str(path))
            owned = path.stat().st_ino
            controls.settimeout(0.1)
            while not done.is_set() and not STOP.is_set():
                try:
                    raw, client = controls.recvfrom(128)
                except socket.timeout:
                    continue
                command = raw.rstrip(b"\x00\r\n")
                code = BUTTONS.get(command)
                if client:
                    try:
                        controls.sendto(b"1" if code or command == b"CMDSTATEQUERY" else b"0", client)
                    except OSError:
                        pass
                if code:
                    conn.sendall(code)
    except OSError as exc:
        if not done.is_set():
            print("Go buttons unavailable:", exc, flush=True)
    finally:
        if owned is not None and path.is_socket() and path.stat().st_ino == owned:
            path.unlink(missing_ok=True)


def serve_status(bind: str, port: int) -> None:
    """Answer status polls with one JSON line per connection."""

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((bind, port))
    server.listen(4)
    server.settimeout(0.5)
    try:
        while not STOP.is_set():
            try:
                conn, _addr = server.accept()
            except socket.timeout:
                continue
            try:
                blob = (json.dumps(status_snapshot()) + "\n").encode("utf-8")
                conn.sendall(blob)
            except OSError:
                pass
            finally:
                conn.close()
    finally:
        server.close()


def reset_playback() -> None:
    """Forget the painted media time at the start of a stream."""

    global PLAYBACK_MS
    with PLAYBACK_LOCK:
        PLAYBACK_MS = -1


def note_painted(media_ms: int) -> None:
    """Record the media time of a frame that is now on the panel."""

    global PLAYBACK_MS
    with PLAYBACK_LOCK:
        PLAYBACK_MS = int(media_ms)


def playback_ms() -> int:
    """Return the media time of the newest painted frame, or -1 before the first."""

    with PLAYBACK_LOCK:
        return PLAYBACK_MS


def audio_target_ms(painted_ms: int, latency_ms: int = AUDIO_LATENCY_MS) -> int:
    """Return the media time that should be written so heard audio matches the picture."""

    return int(painted_ms) + int(latency_ms)


def audio_looped(painted_ms: int, last_painted_ms: int) -> bool:
    """Return whether the painted media time jumped backward for a loop or seek."""

    return last_painted_ms >= 0 and painted_ms >= 0 and painted_ms < last_painted_ms


def audio_action(
    chunk_ms: int,
    painted_ms: int,
    started: bool,
    preroll_ms: int = AUDIO_PREROLL_MS,
    latency_ms: int = AUDIO_LATENCY_MS,
    slack_ms: int = AUDIO_SLACK_MS,
    chunk_ms_len: int = AUDIO_CHUNK_MS,
) -> str:
    """Decide whether one audio chunk should wait, play, or be dropped.

    Compare the packet with the last painted frame plus the speaker buffer.
    AudioSync filters transient differences during continuous playback.
    """

    if painted_ms < 0:
        return "wait"
    target = audio_target_ms(painted_ms, latency_ms if started else preroll_ms)
    if chunk_ms + chunk_ms_len < target - slack_ms:
        return "drop"
    if chunk_ms > target + slack_ms:
        return "wait"
    return "play"


class AudioSync:
    """Keep PCM continuous through short bursts of video or network jitter."""

    def __init__(self):
        self.direction = None
        self.count = 0

    def decide(self, chunk_ms, painted_ms, started, backlog):
        if not started or painted_ms < 0:
            self.count = 0
            return audio_action(chunk_ms, painted_ms, started)

        action = audio_action(chunk_ms, painted_ms, True, slack_ms=2 * AUDIO_CHUNK_MS)
        if action == "play" or action != self.direction:
            self.count = 0
        self.direction = action
        if action == "play":
            return action

        # A large clock jump needs immediate correction. Otherwise require
        # three consecutive chunks drifting in the same direction.
        if abs(chunk_ms - audio_target_ms(painted_ms)) < 6 * AUDIO_CHUNK_MS:
            self.count += 1
            if self.count < 3:
                return "play"
            # Dropping the only available packet creates a gap without
            # catching up. Wait for a replacement to be queued first.
            if action == "drop" and not backlog:
                return "play"

        # A held packet is checked repeatedly until the picture catches up.
        # After a drop, collect fresh evidence before dropping another.
        self.count = 3 if action == "wait" else 0
        return action


def aplay_error(player: subprocess.Popen) -> str:
    """Return stderr from an ``aplay`` process that has already exited."""

    err = b""
    if player.stderr is not None:
        err = player.stderr.read()
    text = err.decode("utf-8", errors="replace").strip()
    if text:
        return text
    return f"aplay exited {player.returncode}"


def play_audio(audio_q: queue.Queue, device: str, report: dict, session_done: threading.Event) -> None:
    """Play queued PCM chunks through ``aplay``."""

    player = None
    played = 0
    started = False
    pending = None
    sync = AudioSync()
    last_painted = -1
    realigning = False

    def stop_aplay() -> None:
        nonlocal player
        if player is None:
            return
        if player.poll() is None:
            if player.stdin is not None:
                try:
                    player.stdin.close()
                except OSError:
                    pass
            player.terminate()
            try:
                player.wait(timeout=2)
            except subprocess.TimeoutExpired:
                player.kill()
                player.wait()
        player = None

    try:
        while not session_done.is_set() and not STOP.is_set():
            if pending is None:
                try:
                    pending = audio_q.get(timeout=0.05)
                except queue.Empty:
                    if STOP.is_set():
                        break
                    continue
            if pending is None:
                break
            painted = playback_ms()
            if audio_looped(painted, last_painted):
                started = False
                realigning = True
                stop_aplay()
            last_painted = painted
            media_ms, payload = pending
            if realigning and media_ms > painted + AUDIO_LOOP_AHEAD_MS:
                report["audio_dropped"] = int(report.get("audio_dropped") or 0) + 1
                pending = None
                continue
            action = sync.decide(int(media_ms), painted, started, backlog=not audio_q.empty())
            if action == "wait":
                if STOP.is_set():
                    return
                session_done.wait(0.005)
                continue
            pending = None
            if action == "drop":
                report["audio_dropped"] = int(report.get("audio_dropped") or 0) + 1
                continue
            started = True
            realigning = False
            if player is None:
                print("audio", device, flush=True)
                player = subprocess.Popen(
                    [
                        "aplay",
                        "-D",
                        device,
                        "-f",
                        "S16_LE",
                        "-c",
                        str(AUDIO_CHANNELS),
                        "-r",
                        str(AUDIO_RATE),
                        "-t",
                        "raw",
                        "-B",
                        str(AUDIO_BUFFER_US),
                        "-F",
                        str(AUDIO_PERIOD_US),
                        "-R",
                        str(AUDIO_START_US),
                        "-q",
                    ],
                    stdin=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            if player.stdin is None:
                report["audio_error"] = "aplay stdin missing"
                print("audio error", report["audio_error"], flush=True)
                break
            if player.poll() is not None:
                report["audio_error"] = aplay_error(player)
                print("audio error", report["audio_error"], flush=True)
                break
            player.stdin.write(payload)
            player.stdin.flush()
            played += len(payload)
            report["audio_played_bytes"] = played
        if player is not None and player.poll() is None:
            if player.stdin is not None:
                player.stdin.close()
            player.wait(timeout=8)
        if player is not None and player.returncode not in (0, None) and "audio_error" not in report:
            report["audio_error"] = aplay_error(player)
            print("audio error", report["audio_error"], flush=True)
    except Exception as exc:  # noqa: BLE001 - keep the listener alive after an audio error
        report["audio_error"] = str(exc)
        print("audio error", report["audio_error"], flush=True)
    finally:
        stop_aplay()


class ReceiverMetrics:
    """Measure frame events on the Go, independently of host polling."""

    def __init__(self):
        self.events = {name: deque(maxlen=240) for name in ("received", "decoded", "painted")}
        self.decode_ms = deque(maxlen=120)
        self.paint_ms = deque(maxlen=120)
        self.late_frames = 0

    def mark(self, name, now):
        times = self.events[name]
        if name == "painted" and times and now - times[-1] > 1.5 / 24:
            self.late_frames += 1
        times.append(now)

    def snapshot(self, now):
        fields = {"late_frames": self.late_frames}
        for name, times in self.events.items():
            while times and times[0] < now - 5:
                times.popleft()
            # Include idle time when a stream stalls between updates.
            span = max(times[-1], now - 1 / 24) - times[0] if times else 0
            fields[name + "_fps"] = (len(times) - 1) / span if span > 0 else 0.0
        for name, samples in (("decode_ms", self.decode_ms), ("paint_ms", self.paint_ms)):
            fields[name] = sum(samples) / len(samples) if samples else 0.0
        return fields


def serve_stream(
    conn: socket.socket,
    audio_server: socket.socket,
    config: dict,
    fb: display.Framebuffer | None = None,
    close_fb: bool = True,
) -> dict:
    """Decode and paint one connected stream, then return the session report."""

    report = {
        "video_received": 0,
        "video_decoded": 0,
        "video_painted": 0,
        "audio_packets": 0,
        "audio_played_bytes": 0,
    }
    shm = shared_memory.SharedMemory(create=True, size=SLOTS * BGRX_BYTES)
    job_q, result_q, workers = display.start_workers(shm.name)
    free_slots = list(range(SLOTS))
    inflight = {}
    queued = {}
    held = {}
    own_fb = fb is None
    if fb is None:
        fb = display.Framebuffer()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    audio_conn = None
    audio_server.settimeout(8)
    try:
        audio_conn, _audio_addr = audio_server.accept()
        audio_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except socket.timeout:
        report["audio_error"] = "audio connection timeout"

    reset_playback()
    frame_media = {}
    metrics = ReceiverMetrics()
    packets = queue.Queue()
    audio_q = queue.Queue()
    session_done = threading.Event()

    def write_status() -> None:
        set_status(
            waiting=False,
            streaming=True,
            painted=report["video_painted"],
            decoded=report["video_decoded"],
            received=report["video_received"],
            pending=len(inflight) + len(held) + len(queued),
            **metrics.snapshot(time.perf_counter()),
            audio_packets=report["audio_packets"],
            audio_dropped=report.get("audio_dropped", 0),
            audio_played_bytes=report.get("audio_played_bytes", 0),
            audio_error=report.get("audio_error", ""),
            message="streaming",
        )

    def reader() -> None:
        try:
            while not STOP.is_set():
                packet = recv_packet(conn)
                packets.put((packet, time.perf_counter()))
                if packet is None or packet[0] == TYPE_END:
                    break
        except Exception as exc:  # noqa: BLE001 - the parent records a dead reader
            packets.put((("reset", str(exc)), time.perf_counter()))

    def audio_reader() -> None:
        if audio_conn is None:
            return
        try:
            while not STOP.is_set():
                packet = recv_packet(audio_conn)
                if packet is None or packet[0] == TYPE_END:
                    break
                kind, _index, media_ms, payload = packet[:4]
                if kind == TYPE_AUDIO:
                    report["audio_packets"] += 1
                    audio_q.put((media_ms, payload))
        except Exception as exc:  # noqa: BLE001 - a dead audio socket ends playback
            report["audio_error"] = str(exc)

    audio_thread = threading.Thread(
        target=play_audio,
        args=(audio_q, resolve_audio_device(str(config.get("audio_device") or "")), report, session_done),
        daemon=True,
    )
    reader_thread = threading.Thread(target=reader, daemon=True)
    audio_reader_thread = threading.Thread(target=audio_reader, daemon=True)

    def relay_results() -> None:
        # Wake the same event loop for socket arrivals and completed JPEGs.
        while True:
            result = result_q.get()
            if result is None:
                return
            packets.put((("decoded", result), time.perf_counter()))

    relay = threading.Thread(target=relay_results, daemon=True)
    relay.start()
    audio_thread.start()
    reader_thread.start()
    audio_reader_thread.start()

    def paint_ready(force: bool) -> None:
        while held:
            candidate = min(held)
            smaller_waiting = any(index < candidate for index in inflight) or any(
                index < candidate for index in queued
            )
            if smaller_waiting and not force:
                break
            slot = held.pop(candidate)
            media_ms, shifts, mode, bitmap, mosaic_w, mosaic_h = frame_media.pop(candidate)
            raw = memoryview(shm.buf)[slot * BGRX_BYTES : (slot + 1) * BGRX_BYTES]
            try:
                start = time.perf_counter()
                if shifts:
                    fb.paint_aligned(raw, *shifts)
                elif mode == reconstruct.MODE_RESIDUAL:
                    fb.paint_residual(raw)
                elif mode == reconstruct.MODE_TILES:
                    fb.scatter_tiles(raw, bitmap, mosaic_w, mosaic_h)
                else:
                    fb.paint_raw(raw)
            except Exception as exc:  # noqa: BLE001 - keep the last good frame
                report["paint_error"] = str(exc)
            else:
                report["video_painted"] += 1
                done = time.perf_counter()
                metrics.paint_ms.append((done - start) * 1000)
                metrics.mark("painted", done)
                note_painted(media_ms)
            del raw
            free_slots.append(slot)

    def take_result(result, arrived) -> None:
        index, slot, decode_ms, error = result
        inflight.pop(index)
        if error:
            report["decode_error"] = error
            frame_media.pop(index)
            free_slots.append(slot)
        else:
            report["video_decoded"] += 1
            metrics.mark("decoded", arrived)
            metrics.decode_ms.append(decode_ms)
            held[index] = slot
        # A failed earlier frame also unblocks later successful frames.
        paint_ready(False)

    def submit_ready() -> None:
        while queued and free_slots and len(inflight) < WORKERS and len(held) < WORKERS:
            index = min(queued)
            payload = queued.pop(index)
            slot = free_slots.pop()
            inflight[index] = slot
            if isinstance(payload, tuple):
                blob, width, height = payload
                job_q.put((slot, index, blob, width, height))
            else:
                job_q.put((slot, index, payload))

    deadline = None
    last_status = 0.0
    try:
        while not STOP.is_set():
            now = time.perf_counter()
            if deadline is not None and (not inflight or now >= deadline):
                break
            if now - last_status >= 0.25:
                write_status()
                last_status = now
            try:
                packet, arrived = packets.get(timeout=0.25)
            except queue.Empty:
                continue
            if packet is None or packet[0] in ("reset", TYPE_END):
                if packet and packet[0] == "reset":
                    report["recv_error"] = packet[1]
                deadline = time.perf_counter() + 3.0
                continue
            if packet[0] == "decoded":
                take_result(packet[1], arrived)
            elif packet[0] in (TYPE_VIDEO, TYPE_ALIGNED):
                kind, index, media_ms, payload = packet[:4]
                flags = packet[4] if len(packet) >= 5 else 0
                if kind == TYPE_VIDEO and flags == reconstruct.MODE_SKIP:
                    report["video_received"] += 1
                    report["video_painted"] += 1
                    metrics.mark("received", arrived)
                    metrics.mark("painted", time.perf_counter())
                    note_painted(int(media_ms))
                    continue
                shifts = None
                mode = reconstruct.MODE_FULL
                bitmap = None
                mosaic_w, mosaic_h = display.SCREEN_W, display.SCREEN_H
                if kind == TYPE_ALIGNED:
                    if display.PAINT_ALIGNED is None or len(payload) <= ROW_SHIFTS.size:
                        raise ValueError("Unsupported or incomplete aligned video packet")
                    shifts = ROW_SHIFTS.unpack_from(payload)
                    if max(map(abs, shifts)) > 6:
                        raise ValueError("Channel shift is outside the supported range")
                    payload = payload[ROW_SHIFTS.size:]
                elif flags == reconstruct.MODE_TILES:
                    if display.SCATTER_TILES is None or len(payload) <= reconstruct.BITMAP_BYTES:
                        raise ValueError("Unsupported or incomplete tile packet")
                    bitmap = payload[: reconstruct.BITMAP_BYTES]
                    payload = payload[reconstruct.BITMAP_BYTES :]
                    mosaic_w, mosaic_h = reconstruct.mosaic_size(bitmap)
                    if reconstruct.jpeg_size(payload) != (mosaic_w, mosaic_h):
                        raise ValueError("Tile JPEG does not match the bitmap")
                    mode = reconstruct.MODE_TILES
                elif flags == reconstruct.MODE_RESIDUAL:
                    if display.PAINT_RESIDUAL is None:
                        raise ValueError("Unsupported residual packet")
                    mode = reconstruct.MODE_RESIDUAL
                report["video_received"] += 1
                metrics.mark("received", arrived)
                frame_media[index] = (int(media_ms), shifts, mode, bitmap, mosaic_w, mosaic_h)
                if mode == reconstruct.MODE_TILES:
                    queued[index] = (payload, mosaic_w, mosaic_h)
                else:
                    queued[index] = payload
            submit_ready()
        paint_ready(True)
        write_status()
    finally:
        # A pending chunk may be ahead of the final painted frame forever.
        # A queue sentinel alone cannot wake the worker in that state.
        session_done.set()
        result_q.put(None)
        relay.join(timeout=1)
        display.stop_workers(job_q, workers)
        audio_q.put(None)
        audio_thread.join(timeout=10)
        conn.close()
        if audio_conn is not None:
            audio_conn.close()
        reader_thread.join(timeout=1)
        audio_reader_thread.join(timeout=1)
        if close_fb or own_fb:
            fb.close()
        shm.close()
        shm.unlink()
    return report


def handle_stop(_signum, _frame) -> None:
    """Ask the wait loop to restore the player and exit."""

    STOP.set()


def main() -> None:
    """Wait for stream connections until a stop signal arrives."""

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass
    config = load_config()
    bind = str(config.get("bind") or "0.0.0.0")
    video_port = int(config.get("video_port") or 8766)
    audio_port = int(config.get("audio_port") or 8767)
    status_port = int(config.get("status_port") or 8768)

    status_thread = threading.Thread(target=serve_status, args=(bind, status_port), daemon=True)
    status_thread.start()

    video_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    video_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    video_server.bind((bind, video_port))
    video_server.listen(1)
    video_server.settimeout(0.5)

    audio_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    audio_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    audio_server.bind((bind, audio_port))
    audio_server.listen(1)

    print("listening", bind, video_port, audio_port, status_port, flush=True)
    set_status(waiting=True, streaming=False, holding=False, hold_remaining_s=0.0, message="waiting")
    fb = None
    panel_held = False
    hold_deadline = 0.0

    def release_panel() -> None:
        nonlocal fb, panel_held, hold_deadline
        if fb is not None:
            try:
                fb.close()
            except Exception as exc:  # noqa: BLE001 - still restore the stock player
                print("framebuffer close", exc, flush=True)
            fb = None
        if panel_held:
            restore_player()
            panel_held = False
        hold_deadline = 0.0
        set_status(waiting=True, streaming=False, holding=False, hold_remaining_s=0.0, message="waiting")

    def publish_hold() -> None:
        remaining = hold_remaining(hold_deadline, time.monotonic())
        set_status(
            waiting=True,
            streaming=False,
            holding=True,
            hold_remaining_s=remaining,
            message="holding",
        )

    try:
        while not STOP.is_set():
            if panel_held and hold_remaining(hold_deadline, time.monotonic()) <= 0:
                release_panel()
            elif panel_held:
                publish_hold()
            try:
                conn, addr = video_server.accept()
            except socket.timeout:
                continue
            print("client", addr, flush=True)
            stop_player()
            try:
                if fb is None:
                    fb = display.Framebuffer()
                panel_held = True
                hold_deadline = 0.0
                set_status(
                    waiting=False,
                    streaming=True,
                    holding=False,
                    hold_remaining_s=0.0,
                    message="streaming",
                    painted=0,
                    received=0, decoded=0, pending=0,
                    **ReceiverMetrics().snapshot(time.perf_counter()),
                )
                buttons_done = threading.Event()
                buttons = threading.Thread(target=relay_buttons, args=(conn, buttons_done), daemon=True)
                buttons.start()
                try:
                    serve_stream(conn, audio_server, config, fb=fb, close_fb=False)
                finally:
                    buttons_done.set()
                    buttons.join(timeout=1)
            except Exception as exc:  # noqa: BLE001 - hold the panel so the next send can retry
                print("stream error", exc, flush=True)
                set_status(message=str(exc))
                try:
                    conn.close()
                except OSError:
                    pass
            if panel_held:
                hold_deadline = time.monotonic() + HOLD_SECONDS
                publish_hold()
            else:
                restore_player()
                set_status(waiting=True, streaming=False, holding=False, hold_remaining_s=0.0, message="waiting")
    finally:
        STOP.set()
        release_panel()
        video_server.close()
        audio_server.close()
        status_thread.join(timeout=2)


if __name__ == "__main__":
    main()
