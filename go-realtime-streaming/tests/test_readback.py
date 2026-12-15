"""Readback parity and frame metadata across clip boundaries."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from go_realtime_streaming import stream
from go_realtime_streaming.calibration import DEFAULT_CALIBRATION, weave_uniforms
from go_realtime_streaming.weave import ArrayWeaver


class TestReadback(unittest.TestCase):
    def test_pixel_order_and_drain(self):
        uniforms = weave_uniforms(DEFAULT_CALIBRATION)
        uniforms.update(screenSize=(73, 96), pitch=14.0, tilt=-0.15)
        frames = np.random.default_rng(11).integers(256, size=(5, 66, 16, 12, 3), dtype=np.uint8)
        try:
            direct = ArrayWeaver(uniforms)
        except RuntimeError as exc:
            if "no OpenGL context" in str(exc):
                self.skipTest(str(exc))
            raise
        expected = []
        try:
            for frame in frames:
                output = direct.weave_layers(frame)
                raw = direct.framebuffer.read(components=3, alignment=1)
                reference = np.frombuffer(raw, np.uint8).reshape(96, 73, 3)[::-1]
                np.testing.assert_array_equal(output, reference)
                expected.append(reference)
                direct.release(output)
        finally:
            direct.close()
        buffered = ArrayWeaver(uniforms, async_readback=True)
        try:
            for count in (1, 5):
                self.assertIsNone(buffered.weave_layers(frames[0]))
                for index in range(1, count):
                    output = buffered.weave_layers(frames[index])
                    np.testing.assert_array_equal(output, expected[index - 1])
                    buffered.release(output)
                output = buffered.drain()
                np.testing.assert_array_equal(output, expected[count - 1])
                buffered.release(output)
                self.assertIsNone(buffered.drain())
        finally:
            buffered.close()

    def test_async_timestamps_and_final_frame(self):
        path = Path(__file__)
        options = stream.StreamOptions(path, "test", checkpoint=path, async_readback=True)
        pipeline = Mock(timings={"weave_ms": 3.0})
        pipeline.render.side_effect = [None, b"first"]
        pipeline.weaver.drain.return_value = b"last"
        video = Mock()
        video.read.side_effect = [1, 2, None]
        audio = Mock(error="", start_s=0)
        audio.read.return_value = None
        sender = Mock()
        sender.send.return_value = 1.5
        poller = Mock()
        poller.snapshot.return_value = {}
        with patch.multiple(
            stream, probe_video=Mock(return_value={"width": 16, "height": 16}),
            wait_for_listener=Mock(), Sender=Mock(return_value=sender),
            StatusPoller=Mock(return_value=poller), StreamPipeline=Mock(return_value=pipeline),
            PacedStream=Mock(), PrefetchStream=Mock(return_value=video),
            AudioPipe=Mock(return_value=audio), encode_jpeg_420=lambda frame, quality, *, optimize: frame,
        ):
            stats = stream.stream_clip(options)
        self.assertEqual([call.args[1:] for call in sender.send.call_args_list],
                         [(0, 0, b"first"), (1, 41, b"last")])
        self.assertGreater(stats["video_sent_mbps"], 0.0)
        self.assertAlmostEqual(stats["video_sent_mbps"] / stats["sender_fps"], 4.5 * 8 / 1_000_000)
        self.assertEqual(stats["weave_ms"], 3.0)
        self.assertEqual(stats["send_latency_ms"], 1.5)
