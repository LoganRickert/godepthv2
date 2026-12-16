import base64
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from go_realtime_streaming.cast import BrowserCast, ORIGIN, PCM_BYTES


def wait_for_session(server):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        session = server.claim()
        if session:
            return session
        time.sleep(0.01)
    pytest.fail("The cast did not start")


def test_tab_receiver():
    manifest = Path(__file__).parents[1] / "browser-extension" / "manifest.json"
    key = base64.b64decode(json.loads(manifest.read_text())["key"])
    extension_id = "".join(chr(97 + int(c, 16)) for c in hashlib.sha256(key).hexdigest()[:32])
    assert ORIGIN == "chrome-extension://" + extension_id
    server = BrowserCast(port=0)
    url = f"ws://127.0.0.1:{server.server.socket.getsockname()[1]}"
    try:
        with pytest.raises(InvalidStatus):
            connect(url, origin="https://example.org")
        with connect(url, origin=ORIGIN) as ws:
            for color in [(255, 0, 0), (0, 0, 255)]:
                frame = np.full((16, 16, 3), color, np.uint8)
                ws.send(b"V" + cv2.imencode(".jpg", frame)[1].tobytes())
            ws.send(b"A" + bytes(PCM_BYTES))
            source = wait_for_session(server)
            assert server.claim() is None
            assert source.audio.get(timeout=2) == bytes(7680)
            assert source.read()[0, 0, 0] > 250
        assert source.done.wait(2)
        assert source.read() is None
        assert server.claim() is None
        with connect(url, origin=ORIGIN) as ws:
            ws.send(b"A" + bytes(PCM_BYTES))
            assert server.claim() is None
            ws.send(b"V" + cv2.imencode(".jpg", frame)[1].tobytes())
            second = wait_for_session(server)
            assert second is not source
            assert second.read().shape == (16, 16, 3)
            second.close()
            assert second.done.is_set()
    finally:
        server.close()

def test_cast_pan_uses_current_video_size_and_reaches_renderer(monkeypatch):
    from unittest.mock import Mock, patch
    from go_realtime_streaming import gui, stream
    from go_realtime_streaming.video import extract_window

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = gui.QApplication.instance() or gui.QApplication([])
    window = gui.StreamWindow()
    frame = np.zeros((540, 960, 3), np.uint8)
    frame[:, :480, 0] = 255
    frame[:, 480:, 2] = 255
    session = Mock()
    session.take.return_value = None
    options = stream.StreamOptions(None, "test", checkpoint=Path(__file__), cast_session=session,
                                   zoom=1.0, async_readback=False)
    pipeline = Mock(timings={})
    pipeline.render.return_value = b"frame"
    sender = Mock()
    sender.send.return_value = 0.5
    poller = Mock()
    poller.snapshot.return_value = {}

    def frames():
        yield frame
        assert not window.offset_slider.isEnabled()
        window.fit_height_button.click()
        assert window.offset_slider.isEnabled()
        assert window.offset_slider.maximum() == 656
        assert window.offset_slider.value() == 328
        window.offset_slider.setValue(0)
        yield frame
        window.offset_slider.setValue(656)
        window.on_stats(dict(stream.empty_stats(), cast_size=(960, 540)))
        yield frame
        yield frame[::2, ::2]
        assert window.offset_slider.value() == 328
        zoom = window.zoom
        window.center_button.click()
        assert window.offset_slider.value() == options.offset_x == 164
        assert options.zoom == zoom
        assert not window.center_button.isEnabled()
        window.zoom_slider.setValue(100)
        assert not window.offset_slider.isEnabled()
        yield None

    session.read.side_effect = frames()
    try:
        with patch("go_realtime_streaming.cast.BrowserCast"), patch.multiple(
            stream, wait_for_listener=Mock(), Sender=Mock(return_value=sender),
            StatusPoller=Mock(return_value=poller), StreamPipeline=Mock(return_value=pipeline),
            encode_jpeg_420=lambda frame, quality, *, optimize: frame,
        ):
            window.source_size = (540, 960)
            window.zoom_slider.setValue(200)
            window.offset_slider.setValue(0)
            window.center_button.click()
            assert window.offset_slider.value() == 135
            assert window.zoom == 2.0
            window.zoom_slider.setValue(100)
            window.cast_box.setChecked(True)
            window.worker = Mock(options=options)
            stream.stream_clip(options, on_stats=window.on_stats)
            controls = pipeline.set_controls.call_args_list
            for i, channel in [(1, 0), (2, 2)]:
                params = controls[i].kwargs
                image = extract_window(frame, params["offset_x"], params["zoom"])
                assert np.all(image[:, :, channel] == 255)
    finally:
        window.worker = None
        window.close()
