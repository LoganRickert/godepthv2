"""Receiver timing and event-driven decode scheduling."""

import queue
import socket
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "go"))
import listener


class TestReceiver(unittest.TestCase):
    def test_audio_releases_speaker_when_video_clock_stops(self):
        done = threading.Event()
        packets = queue.Queue()
        packets.put((listener.AUDIO_PREROLL_MS, b"pcm"))
        packets.put((60000, b"future"))
        player = Mock(returncode=0)
        player.poll.side_effect = lambda: 0 if player.wait.called else None
        waiting = threading.Event()

        def clock():
            if packets.empty():
                waiting.set()
            return 0

        with patch.object(listener, "playback_ms", clock), patch.object(
            listener.subprocess, "Popen", return_value=player
        ):
            worker = threading.Thread(target=listener.play_audio, args=(packets, "test", {}, done), daemon=True)
            worker.start()
            try:
                self.assertTrue(waiting.wait(1))
            finally:
                done.set()
                worker.join(1)
            self.assertFalse(worker.is_alive())
            player.stdin.write.assert_called_once_with(b"pcm")
            player.stdin.close.assert_called_once()
            player.wait.assert_called()

    def test_rates_use_frame_timestamps(self):
        metrics = listener.ReceiverMetrics()
        for index in range(150):
            metrics.mark("painted", index / 24)
        self.assertAlmostEqual(metrics.snapshot(149.7 / 24)["painted_fps"], 24)
        metrics.mark("painted", 151 / 24)
        self.assertEqual(metrics.snapshot(151 / 24)["late_frames"], 1)
        self.assertEqual(metrics.snapshot(20)["painted_fps"], 0)

    def test_out_of_order_drain(self):
        for error in ("", "bad jpeg"):
            with self.subTest(error=error):
                self.run_session(error)

    def test_shift_metadata_follows_decode_order(self):
        self.run_session("", aligned=True)

    def run_session(self, error, aligned=False):
        results = queue.Queue()
        jobs = Mock()
        memory = Mock(buf=bytearray(8))
        slots = {}

        def submit(job):
            slot, index, payload = job
            memory.buf[slot] = index
            self.assertEqual(payload, b"jpeg")
            slots[index] = slot
            if index == 2:
                results.put((2, slot, 15, ""))
                results.put((1, slots[1], 25, error))

        jobs.put.side_effect = submit
        painted = []
        framebuffer = Mock()
        framebuffer.paint_raw.side_effect = lambda raw: painted.append(raw[0])
        framebuffer.paint_aligned.side_effect = lambda raw, b, r: painted.append((raw[0], b, r))
        audio = Mock()
        audio.accept.side_effect = socket.timeout
        packets = [(listener.TYPE_VIDEO, i, i * 42, b"jpeg") for i in (1, 2)] + [None]
        if aligned:
            packets[0] = (listener.TYPE_ALIGNED, 1, 42, listener.ROW_SHIFTS.pack(-2, 3) + b"jpeg")
        with patch.object(listener.display, "PAINT_ALIGNED", Mock()), patch.object(listener, "BGRX_BYTES", 1), patch.object(
            listener.shared_memory, "SharedMemory", return_value=memory
        ), patch.object(listener.display, "start_workers", return_value=(jobs, results, [])), patch.object(
            listener, "play_audio"
        ), patch.object(listener, "recv_packet", side_effect=packets), patch.object(listener, "STATUS", {}):
            listener.serve_stream(Mock(), audio, {}, fb=framebuffer)
            stats = listener.status_snapshot()
        self.assertEqual(painted, [2] if error else [(1, -2, 3) if aligned else 1, 2])
        self.assertEqual(stats["pending"], 0)
        self.assertEqual(stats["painted"], len(painted))
        self.assertEqual(stats["decoded"], len(painted))
        self.assertEqual(stats["decode_ms"], 15 if error else 20)
        self.assertEqual(stats["received"], 2)

    def test_hybrid_updates_the_framebuffer(self):
        import numpy as np
        import reconstruct

        width, height = reconstruct.SCREEN_W, reconstruct.SCREEN_H
        tile = reconstruct.TILE
        frame_bytes = width * height * 4

        def canvas(value):
            image = np.zeros((height, width, 4), np.uint8)
            image[:, :, :3] = value
            image[:, :, 3] = 255
            return bytearray(image.tobytes())

        def paint_case(packets, start, scatter=False, residual=False):
            memory = Mock()
            memory.buf = bytearray(frame_bytes)
            results = queue.Queue()
            jobs = Mock()

            def submit(job):
                if len(job) == 5:
                    slot, index, _blob, mosaic_w, mosaic_h = job
                    raw = np.zeros((mosaic_h, mosaic_w, 4), np.uint8)
                    raw[:, :, 0] = 200
                    memory.buf[: mosaic_w * mosaic_h * 4] = raw.tobytes()
                else:
                    slot, index, _blob = job
                    raw = np.zeros((height, width, 4), np.uint8)
                    raw[:, :, :3] = 200
                    memory.buf[:frame_bytes] = raw.tobytes()
                results.put((index, slot, 4, ""))

            jobs.put.side_effect = submit
            framebuffer = Mock()
            store = {"buf": canvas(start)}

            def scatter_tiles(raw, bitmap, mosaic_w, mosaic_h):
                reconstruct.scatter_bgrx(store["buf"], raw[: mosaic_w * mosaic_h * 4], bitmap)

            def paint_residual(raw):
                dest = np.frombuffer(store["buf"], np.uint8).reshape(height, width, 4)
                src = np.frombuffer(bytes(raw[:frame_bytes]), np.uint8).reshape(height, width, 4)
                added = dest[:, :, :3].astype(np.int16) + src[:, :, :3].astype(np.int16) - 128
                dest[:, :, :3] = np.clip(added, 0, 255)

            framebuffer.scatter_tiles.side_effect = scatter_tiles
            framebuffer.paint_residual.side_effect = paint_residual
            audio = Mock()
            audio.accept.side_effect = socket.timeout
            with patch.object(listener.display, "SCATTER_TILES", Mock() if scatter else None), patch.object(
                listener.display, "PAINT_RESIDUAL", Mock() if residual else None
            ), patch.object(listener, "SLOTS", 1), patch.object(listener, "BGRX_BYTES", frame_bytes), patch.object(
                listener.shared_memory, "SharedMemory", return_value=memory
            ), patch.object(listener.display, "start_workers", return_value=(jobs, results, [])), patch.object(
                listener, "play_audio"
            ), patch.object(listener, "recv_packet", side_effect=packets), patch.object(listener, "STATUS", {}):
                listener.serve_stream(Mock(), audio, {}, fb=framebuffer)
            return np.frombuffer(store["buf"], np.uint8).reshape(height, width, 4).copy()

        skipped = paint_case([(listener.TYPE_VIDEO, 1, 40, b"", reconstruct.MODE_SKIP), None], 12)
        self.assertTrue(np.all(skipped[:, :, 0] == 12))

        mask = np.zeros((reconstruct.GRID_ROWS, reconstruct.GRID_COLS), np.uint8)
        mask[0, 0] = 1
        bitmap = np.packbits(mask.reshape(-1), bitorder="little").tobytes()
        sof = bytes([8, 0, tile, 0, tile, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
        jpeg = b"\xff\xd8\xff\xc0" + (len(sof) + 2).to_bytes(2, "big") + sof + b"\xff\xd9"
        tiled = paint_case(
            [(listener.TYPE_VIDEO, 1, 40, bitmap + jpeg, reconstruct.MODE_TILES), None],
            12,
            scatter=True,
        )
        self.assertTrue(np.all(tiled[:tile, :tile, 0] == 200))
        self.assertTrue(np.all(tiled[tile : tile * 2, :tile, 0] == 12))

        residual = paint_case(
            [(listener.TYPE_VIDEO, 1, 40, b"jpeg", reconstruct.MODE_RESIDUAL), None],
            250,
            residual=True,
        )
        self.assertTrue(np.all(residual[:, :, :3] == 255))
