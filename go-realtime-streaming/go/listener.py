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
from multiprocessing import shared_memory
from pathlib import Path

import display
from protocol import TYPE_AUDIO, TYPE_END, TYPE_VIDEO, recv_packet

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
        "audio_device": "hw:2,0",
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

    Nothing plays before the first frame. After that, audio follows the painted
    media clock for the whole stream. Chunks more than one chunk behind the
    picture are dropped. Chunks more than one chunk ahead are held. The aplay
    buffer delay is added so the sample that reaches the speaker matches the
    frame on the panel, not the sample just written.
    """

    if painted_ms < 0:
        return "wait"
    target = audio_target_ms(painted_ms, latency_ms if started else preroll_ms)
    if chunk_ms + chunk_ms_len < target - slack_ms:
        return "drop"
    if chunk_ms > target + slack_ms:
        return "wait"
    return "play"


def aplay_error(player: subprocess.Popen) -> str:
    """Return stderr from an ``aplay`` process that has already exited."""

    err = b""
    if player.stderr is not None:
        err = player.stderr.read()
    text = err.decode("utf-8", errors="replace").strip()
    if text:
        return text
    return f"aplay exited {player.returncode}"


def play_audio(audio_q: queue.Queue, device: str, report: dict) -> None:
    """Play queued PCM chunks through ``aplay``."""

    player = None
    played = 0
    started = False
    pending = None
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
        player = None

    try:
        while True:
            painted = playback_ms()
            if audio_looped(painted, last_painted):
                started = False
                realigning = True
                stop_aplay()
                if pending is not None and pending[0] > painted + AUDIO_LOOP_AHEAD_MS:
                    report["audio_dropped"] = int(report.get("audio_dropped") or 0) + 1
                    pending = None
            last_painted = painted
            if pending is None:
                try:
                    pending = audio_q.get(timeout=0.05)
                except queue.Empty:
                    if STOP.is_set():
                        break
                    continue
            if pending is None:
                break
            media_ms, payload = pending
            if realigning and media_ms > painted + AUDIO_LOOP_AHEAD_MS:
                report["audio_dropped"] = int(report.get("audio_dropped") or 0) + 1
                pending = None
                continue
            action = audio_action(int(media_ms), painted, started)
            if action == "wait":
                if STOP.is_set():
                    return
                time.sleep(0.005)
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
        if player is not None and player.poll() is None:
            player.terminate()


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
    frame_media: dict[int, int] = {}
    started = time.perf_counter()
    packets = queue.Queue()
    audio_q = queue.Queue()

    def write_status() -> None:
        wall = time.perf_counter() - started
        painted = report["video_painted"]
        set_status(
            waiting=False,
            streaming=True,
            painted=painted,
            painted_fps=(painted / wall) if wall else 0.0,
            received=report["video_received"],
            audio_packets=report["audio_packets"],
            message="streaming",
        )

    def reader() -> None:
        try:
            while not STOP.is_set():
                packet = recv_packet(conn)
                packets.put(packet)
                if packet is None or packet[0] == TYPE_END:
                    break
        except Exception as exc:  # noqa: BLE001 - the parent records a dead reader
            packets.put(("reset", str(exc)))

    def audio_reader() -> None:
        if audio_conn is None:
            return
        try:
            while not STOP.is_set():
                packet = recv_packet(audio_conn)
                if packet is None or packet[0] == TYPE_END:
                    break
                kind, _index, media_ms, payload = packet
                if kind == TYPE_AUDIO:
                    report["audio_packets"] += 1
                    audio_q.put((media_ms, payload))
        except Exception as exc:  # noqa: BLE001 - a dead audio socket ends playback
            report["audio_error"] = str(exc)

    audio_thread = threading.Thread(
        target=play_audio,
        args=(audio_q, resolve_audio_device(str(config.get("audio_device") or "hw:2,0")), report),
        daemon=True,
    )
    reader_thread = threading.Thread(target=reader, daemon=True)
    audio_reader_thread = threading.Thread(target=audio_reader, daemon=True)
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
            slot, _done_at = held.pop(candidate)
            raw = memoryview(shm.buf)[slot * BGRX_BYTES : (slot + 1) * BGRX_BYTES]
            try:
                fb.paint_raw(raw)
            except Exception as exc:  # noqa: BLE001 - keep the last good frame
                report["paint_error"] = str(exc)
            else:
                report["video_painted"] += 1
                note_painted(frame_media.pop(candidate, 0))
            del raw
            free_slots.append(slot)

    def take_results() -> None:
        while True:
            try:
                index, slot, _decode_ms, error = result_q.get_nowait()
            except queue.Empty:
                break
            inflight.pop(index, None)
            if error:
                report["decode_error"] = error
                free_slots.append(slot)
                continue
            report["video_decoded"] += 1
            held[index] = (slot, time.perf_counter())
            paint_ready(False)

    def submit_ready() -> None:
        while queued and free_slots and len(inflight) < WORKERS and len(held) < WORKERS:
            index = min(queued)
            payload = queued.pop(index)
            slot = free_slots.pop()
            inflight[index] = slot
            job_q.put((slot, index, payload))

    ended = False
    last_status = 0.0
    try:
        while not ended and not STOP.is_set():
            take_results()
            submit_ready()
            now = time.perf_counter()
            if now - last_status >= 0.25:
                write_status()
                last_status = now
            try:
                packet = packets.get(timeout=0.01)
            except queue.Empty:
                continue
            if packet is None:
                break
            if packet[0] == "reset":
                report["recv_error"] = packet[1]
                break
            kind, index, _media_ms, payload = packet
            if kind == TYPE_END:
                ended = True
                break
            if kind != TYPE_VIDEO:
                continue
            report["video_received"] += 1
            frame_media[index] = int(_media_ms)
            queued[index] = payload
            submit_ready()
        deadline = time.perf_counter() + 3.0
        while (inflight or held or queued) and time.perf_counter() < deadline:
            take_results()
            submit_ready()
            time.sleep(0.005)
        take_results()
        paint_ready(True)
        write_status()
    finally:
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
                    painted_fps=0.0,
                )
                serve_stream(conn, audio_server, config, fb=fb, close_fb=False)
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
