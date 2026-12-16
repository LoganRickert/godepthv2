import socket
import threading
from unittest.mock import Mock, patch

from websockets.sync.client import connect

from go_realtime_streaming.cast import BrowserCast, ORIGIN
from go_realtime_streaming.stream import PlaybackClock, Sender
from go_realtime_streaming.video import PrefetchStream
from test_cast import wait_for_session


def test_controls_reach_extension_without_new_frames():
    server = BrowserCast(port=0)
    url = f"ws://127.0.0.1:{server.server.socket.getsockname()[1]}"
    try:
        with socket.create_server(("127.0.0.1", 0)) as listener, connect(url, origin=ORIGIN) as ws:
            sender = Sender(*listener.getsockname())
            conn, _ = listener.accept()
            try:
                ws.send(b"Vframe")
                session = wait_for_session(server)
                sender.listen_controls(session.control)
                conn.sendall(b"TT?NBPS")
                assert [ws.recv(timeout=2) for _ in range(6)] == [
                    "toggle", "toggle", "next", "previous", "play", "pause"
                ]
            finally:
                conn.close()
                sender.close()
    finally:
        server.close()


def test_clock_excludes_paused_time():
    stop = threading.Event()
    with patch("go_realtime_streaming.stream.time.perf_counter", side_effect=[0, 2, 12, 13]):
        clock = PlaybackClock()
        clock.control("toggle")
        clock.control("toggle")
        assert clock.elapsed(stop) == 3
    clock.control("pause")
    stop.set()
    assert clock.elapsed(stop) is None


def test_switch_while_prefetch_queue_full():
    full = threading.Event()
    def frames():
        yield 1
        yield 2
        full.set()
        yield 3
    source = PrefetchStream(Mock(read=Mock(side_effect=frames())))
    assert full.wait(1)
    source.close()
    assert not source.thread.is_alive()
