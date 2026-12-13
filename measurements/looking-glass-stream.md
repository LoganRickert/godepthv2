# Looking Glass Go Streaming Measurements (Repository Supplement)

This note documents network frame streaming from a host workstation running GoDepthV2S to a Looking Glass Go (1440 x 2560 lenticular panel, four Cortex-A53 cores, `libturbojpeg`) over the `LKG1` binary TCP packet format (`src/godepthv2/protocol.py`, `tools/stream_sender.py`).

## Why 4:4:4 JPEG and Four TurboJPEG Processes

A lenticular weave interleaves distinct view subpixels on adjacent horizontal columns, so 4:2:0 chroma subsampling smears color across view boundaries. Encoding woven 1440 x 2560 frames as 4:4:4 JPEG avoids chroma subsampling while shrinking each 14.7 MB raw BGRX framebuffer image to roughly 300-400 KB at quality 40.

An initial single-process Pillow/software decode receiver on the four Cortex-A53 cores had a 467 ms median decode latency and painted only 70 of 534 frames (~2 fps). Hardware video decoding via `ffmpeg -hwaccel v4l2request` on the display's VPU timed out or exited with signal 11 across H.264 and HEVC test clips, leaving CPU JPEG decoding as the working path. Because Python threads invoking `libturbojpeg` concurrently aborted the interpreter, decoding was parallelized across four worker processes, each owning a `libturbojpeg` handle decoding directly to `TJPF_BGRX` with `TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE` into shared memory slots copied via `memoryview`.

### On-Device Decode Benchmark (24 Woven Frames, Quality 40 4:4:4 JPEG, 311 KB)

| Configuration | Wall Time (24 frames) | Sustained Rate (fps) | Median Decode (ms) | Max Decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1 TurboJPEG process | 2,387.9 ms | 10.05 | 99.1 | 99.7 |
| 2 TurboJPEG processes | 1,261.9 ms | 19.02 | 104.2 | 106.8 |
| 3 TurboJPEG processes | 924.3 ms | 25.97 | 108.5 | 121.6 |
| 4 TurboJPEG processes | 811.5 ms | 29.58 | 113.2 | 144.3 |
| 4 horizontal strips (1440 x 640), 4 processes | 1,146.8 ms | 20.93 | 45.6 | 79.9 |

Memory-to-memory copy of one decoded 14.7 MB BGRX frame took a median of 3.7 ms with `memoryview` assignment (4.8 ms with `ctypes.memmove`, 6.3 ms with `mmap.write`, and 48.8 ms with `bytearray` slice assignment).

## Live Streaming Runs

All live runs used GoDepthV2S on the host workstation to estimate depth and weave 1440 x 2560 frames from portrait phone clips, dropping stale frames on the sender or receiver to stay near the media clock.

| Run | Source Cadence | JPEG Quality (4:4:4) | Median JPEG Size | Frames Painted / Sent | Skipped Source Frames | Median Decode (ms) | Median Send (ms) | Sustained Painted Rate |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Pillow software decode (baseline) | 24 fps | 40 | ~300 KB | 70 / 534 | --- | 467.0 | --- | ~2.0 fps |
| 4-process TurboJPEG (silent) | 24 fps | 40 | 304 KB | 477 / 480 | 313 of 793 | 98.2 | 0.09 | 14.2 fps |
| Live 12 fps stream (audio on) | 12 fps | 40 | 400 KB | 1,422 / 1,422 | 20 of 1,442 | 104.7 | 0.10 | 11.83 fps |
| Live 12 fps stream (higher quality) | 12 fps | 55 | 502 KB | 892 / 892 (stopped early) | 113 of 1,005 | --- | 30.1 | stalled / hitched |

### Quality 40 vs. Quality 55 at 12 fps

At 12 fps (83.3 ms frame period) and JPEG quality 40, the live stream painted 1,422 of 1,442 source frames (20 skipped) with a median paint interval of 84.7 ms (11.83 fps), median JPEG size of 400 KB, median TCP send time of 0.1 ms, and median on-device decode latency of 104.7 ms across the four worker processes.

Raising JPEG quality from 40 to 55 increased median payload size by 25% (from 400 KB to 502 KB; separate frame probes on the same clip measured medians of 247 KB at quality 20, 391 KB at quality 40, and 498 KB at quality 55, with host encode time near 13 ms across all three). At quality 55, TCP send backpressure pushed median send time from 0.1 ms to 30.1 ms, causing 113 frame skips in the first 1,005 frames, 310 frames exceeding the 83.3 ms period, and audible audio hitching, so the run was stopped early. Quality 40 therefore represents the current stable ceiling for live 12 fps streaming over this link.
