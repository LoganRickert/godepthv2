"""Profile, wire negotiation, alignment and encoder integration."""
import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from go_realtime_streaming import lenticular, stream
from go_realtime_streaming.calibration import DEFAULT_CALIBRATION, weave_uniforms
from go_realtime_streaming.protocol import ROW_SHIFTS, TYPE_ALIGNED, TYPE_VIDEO, encode_jpeg_420
from go_realtime_streaming.quality import QUALITY_INIT
from go_realtime_streaming.weave import ArrayWeaver


class TestLenticular(unittest.TestCase):
    def test_tables_and_boundary_rows(self):
        bgr = np.random.default_rng(123).integers(0,256,(80,64,3),dtype=np.uint8)
        for shifts in ((0,0),(2,-2),(-6,3)):
            b, r = shifts
            aligned = bgr.copy()
            aligned[:,:,0] = np.roll(bgr[:,:,0],b,axis=0)
            aligned[:,:,2] = np.roll(bgr[:,:,2],r,axis=0)
            for q in (1, 19, 50, 100):
                blob = lenticular.encode(bgr,q,shifts,True)
                with Image.open(io.BytesIO(blob)) as jpeg:
                    self.assertEqual(jpeg.layer[0][1:3],(2,2))
                    self.assertEqual(list(jpeg.quantization.values()), lenticular.quantization(q))
                self.assertEqual(blob,lenticular.encode(aligned,q,(0,0),True))
                self.assertIs(lenticular.shift_bgr(bgr,(0,0)),bgr)
                np.testing.assert_array_equal(lenticular.shift_bgr(bgr,shifts),aligned)
        self.assertEqual(lenticular.quantization(50)[0][:8],[16,15,15,16,17,18,19,20])

    def test_alignment_uses_calibrated_shader_and_drains(self):
        u = weave_uniforms(DEFAULT_CALIBRATION)
        u.update(pitch=234.,tilt=-.268,center=.3076)
        for asynchronous, flip in ((False,0),(True,1)):
            u["flipImageY"] = flip
            try:
                w = ArrayWeaver(u,asynchronous)
            except RuntimeError as exc:
                if "no OpenGL context" in str(exc):
                    self.skipTest(str(exc))
                raise
            try:
                self.assertEqual(lenticular.alignment_rows(w),(-2,2) if flip else (2,-2))
                self.assertIsNone(w.drain())
            finally:
                w.close()

    def test_negotiation_before_connecting(self):
        path = Path(__file__)
        for mode in ("aligned","lenticular"):
            with self.subTest(mode=mode):
                options = stream.StreamOptions(path,"test",checkpoint=path,jpeg_mode=mode)
                with patch.multiple(stream,probe_video=Mock(return_value={}),
                                    wait_for_listener=Mock(return_value={"waiting":True}),Sender=Mock()):
                    with self.assertRaisesRegex(stream.StreamError,"Update"):
                        stream.stream_clip(options)
                    options.transmission_percent=80
                    with self.assertRaisesRegex(stream.StreamError,"1440"):
                        stream.stream_clip(options)
                    stream.Sender.assert_not_called()

    def test_stream_modes(self):
        for mode,offsets,kind in (("tables",(0,0),TYPE_VIDEO),
                                  ("lenticular",(0,0),TYPE_VIDEO),
                                  ("lenticular",(-3,2),TYPE_ALIGNED),
                                  ("aligned",(0,0),TYPE_VIDEO),
                                  ("aligned",(-3,2),TYPE_ALIGNED)):
            with self.subTest(mode=mode,offsets=offsets):
                path=Path(__file__)
                options=stream.StreamOptions(path,"test",checkpoint=path,jpeg_mode=mode)
                pipeline=Mock(timings={})
                frame=np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
                pipeline.render.return_value=frame
                video=Mock()
                video.read.side_effect=[frame,None]
                audio=Mock(error="",start_s=0)
                audio.read.return_value=None
                sender=Mock()
                sender.send.return_value=0.2
                poller=Mock()
                poller.snapshot.return_value={}
                with patch.multiple(stream,probe_video=Mock(return_value={"width":32,"height":32}),
                        wait_for_listener=Mock(return_value={"aligned_v1":True}),
                        Sender=Mock(return_value=sender),StatusPoller=Mock(return_value=poller),
                        StreamPipeline=Mock(return_value=pipeline),PacedStream=Mock(),
                        PrefetchStream=Mock(return_value=video),AudioPipe=Mock(return_value=audio)
                ), patch.object(lenticular,"alignment_rows",return_value=offsets):
                    stats=stream.stream_clip(options)
                self.assertEqual(stats["row_offsets"],offsets)
                self.assertEqual(sender.send.call_args.args[:3],(kind,0,0))
                blob=sender.send.call_args.args[3]
                if kind==TYPE_ALIGNED:
                    self.assertEqual(ROW_SHIFTS.unpack_from(blob),offsets)
                    blob=blob[2:]
                if mode=="aligned":
                    expected=encode_jpeg_420(lenticular.shift_bgr(frame,offsets),QUALITY_INIT,optimize=True)
                    self.assertEqual(blob,expected)
                    with Image.open(io.BytesIO(blob)) as jpeg:
                        tables=list(jpeg.quantization.values())
                    self.assertNotEqual(tables,lenticular.quantization(QUALITY_INIT))
                    with Image.open(io.BytesIO(expected)) as jpeg:
                        self.assertEqual(tables,list(jpeg.quantization.values()))
                else:
                    self.assertEqual(blob,lenticular.encode(frame,24,offsets,True))
