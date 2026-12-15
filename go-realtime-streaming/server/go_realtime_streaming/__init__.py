"""Host streamer for GoDepthV2 realtime playback on a Looking Glass Go."""

import os

from go_realtime_streaming.paths import ensure_godepth_path

# Configure native runtimes before importing Torch or Numba. Respect user overrides.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(6, max(1, (os.cpu_count() or 2) // 2))))

ensure_godepth_path()

__version__ = "1.0.0"
