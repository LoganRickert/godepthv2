"""Exercise the live encode and pacing threads for 60 seconds. No network or audio."""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"go-realtime-streaming"/"server"))
from go_realtime_streaming import stream
from go_realtime_streaming.calibration import DEFAULT_CALIBRATION, weave_uniforms
import numpy as np


def peak_memory():
    if sys.platform == "win32":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD),("peak",ctypes.c_size_t),
                        ("rest",ctypes.c_size_t * 7)]
        m = Counters()
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(process()),ctypes.byref(m),ctypes.sizeof(m)):
            return m.peak / 2**20
    return None


class LimitedVideo(stream.PacedStream):
    remaining = 1440

    def read(self):
        if not self.remaining:
            return None
        self.remaining -= 1
        return super().read()


class LocalSink:
    error = None
    start_s = 0
    samples = []

    def __init__(self,*args):
        pass

    def read(self):
        return None

    def snapshot(self):
        return {}

    def close(self):
        pass

    def send(self,kind,index,media_ms,payload):
        start = time.perf_counter()
        assert kind == stream.TYPE_ALIGNED
        assert stream.ROW_SHIFTS.unpack_from(payload) == (2,-2)
        data = payload[2:]
        assert data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
        pos = 2
        dht = 0
        while data[pos+1] != 0xda:
            length = 2 + int.from_bytes(data[pos+2:pos+4],"big")
            if data[pos+1] == 0xc4:
                dht += length
            pos += length
        self.samples.append((index,media_ms,len(data),dht,start))
        return (time.perf_counter()-start)*1000


def run(path, prefix):
    u = weave_uniforms(DEFAULT_CALIBRATION)
    u.update(pitch=234.,tilt=-.268,center=.3076)
    opts = stream.StreamOptions(path,"offline",jpeg_mode="lenticular",depth=200,
                               video_mbps=33.6,async_readback=True,max_jpeg_quality=100)
    LocalSink.samples.clear()
    timings = []
    original = stream.lenticular.encode
    def timed(*args,**kwargs):
        start = time.perf_counter()
        blob = original(*args,**kwargs)
        timings.append((time.perf_counter()-start)*1000)
        return blob

    with patch.multiple(stream, Sender=LocalSink, StatusPoller=LocalSink, AudioPipe=LocalSink,
                        PacedStream=LimitedVideo,wait_for_listener=lambda *a,**k:{"aligned_v1":True},
                        weave_uniforms=lambda _:u), patch.object(stream.lenticular,"encode",timed):
        stats = stream.stream_clip(opts)
    rows = LocalSink.samples
    sizes = np.array([r[2] for r in rows])
    results = dict(frames=len(rows),skipped=stats["frames_skipped"],dropped=stats["frames_dropped"],
                   wall_s=stats["wall_s"],peak_host_mib=peak_memory(),mean_kb=sizes.mean()/1000,
                   p99_kb=np.percentile(sizes,99)/1000,dht_bytes=np.mean([r[3] for r in rows]),
                   encode_ms=np.percentile(timings,[50,95,99]).tolist(),
                   rolling_24_frame_p99_mbps=np.percentile(np.convolve(sizes,np.ones(24),"valid"),99)*8e-6)
    Path(prefix+".json").write_text(json.dumps(results,indent=2))
    print(results,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip",type=Path)
    parser.add_argument("--output",default="measurements/paced-lenticular")
    args=parser.parse_args()
    run(args.clip,args.output)

