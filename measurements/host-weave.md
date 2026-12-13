# Host Lenticular Weave Timings (Repository Supplement)

This note documents the host-side depth, 66-view synthesis, quilt packing, and 1440 x 2560 lenticular shader weave implemented in `src/godepthv2/cy_fast.py` and `src/godepthv2/closer.py`.

## Pipeline and Measurement Setup

Each input frame comes from a 2.17 s portrait phone clip rotated to `1080 x 1920` (65 frames total: 20 warmup frames followed by 45 timed frames). Every model runs in its own process on a desktop workstation (Intel Core i7-13700K, 64 GiB RAM, NVIDIA GeForce RTX 4070 Ti SUPER 16 GiB, PyTorch with CUDA, OpenGL 3.3, Numba, and Cython).

Two paths were timed with identical pixel output (zero channel difference across all 2,365,440 view-tile pixels and all 3,686,400 woven output pixels):

1. **Cython path (`cy_fast.py`)**: Synchronous frame decode, GPU depth inference, Numba parallel 66-view splat + Cython hole crop, threaded 11 x 6 quilt pack, OpenGL texture upload, lenticular shader draw, and framebuffer readback flip.
2. **Prefetch path (`closer.py`)**: Moves frame decode onto a background prefetch thread (`PrefetchStream`), replaces the Cython hole-mask branch with `cv2.copyTo` before plain cropping, reuses pinned host buffers for depth (`FastDepth`), skips redundant contiguous copies during tile packing (`FastPacker`), and removes the redundant `context.finish()` call before framebuffer readback.

## Warm Median Stage Breakdown (ms)

| Model | Path | Decode | Window | Depth | Views | Pack | Weave | Full Frame | FPS (Median) | Wall FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GoDepthV2 | Cython | 5.77 | 3.14 | 9.38 | 9.56 | 3.41 | 16.2 | 47.7 | 20.96 | 20.68 |
| GoDepthV2 | Prefetch | 0.24 | 3.30 | 10.08 | 7.89 | 3.86 | 16.0 | 41.7 | 24.01 | 23.17 |
| GoDepthV2M | Cython | 5.55 | 3.19 | 8.60 | 9.71 | 3.36 | 15.8 | 46.6 | 21.47 | 21.53 |
| GoDepthV2M | Prefetch | 0.25 | 3.34 | 9.01 | 8.07 | 3.92 | 15.6 | 40.5 | 24.71 | 23.77 |
| GoDepthV2S | Cython | 5.65 | 3.32 | 7.10 | 9.88 | 3.55 | 16.8 | 46.6 | 21.46 | 21.46 |
| GoDepthV2S | Prefetch | 0.25 | 3.34 | 7.09 | 7.60 | 3.84 | 15.9 | 38.3 | 26.11 | 25.68 |

## Spread and Bottlenecks

| Model | Path | Min (ms) | Median (ms) | p95 (ms) | Max (ms) | Peak RSS (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GoDepthV2 | Cython | 41.8 | 47.7 | 52.8 | 54.0 | --- |
| GoDepthV2 | Prefetch | 35.0 | 41.7 | 51.6 | 94.7 | 1.37 |
| GoDepthV2M | Cython | 41.7 | 46.6 | 49.5 | 50.4 | --- |
| GoDepthV2M | Prefetch | 35.8 | 40.5 | 44.9 | 94.0 | 1.38 |
| GoDepthV2S | Cython | 42.0 | 46.6 | 49.5 | 50.1 | --- |
| GoDepthV2S | Prefetch | 34.5 | 38.3 | 41.0 | 47.7 | 1.36 |

Overlapping video decode reduces warm decode wait from ~5.6 ms to 0.24-0.25 ms, and `cv2.copyTo` trims 66-view synthesis from ~9.7 ms to 7.6-8.1 ms. The remaining dominant cost is the OpenGL weave stage (15.6-16.0 ms), of which uploading the full 11 x 6 quilt texture takes 11.0 ms. Warm medians clear the 41.67 ms (24 fps) frame budget on all three models, while occasional thread-pool tile-packing spikes (57.6-58.5 ms on GoDepthV2 and GoDepthV2M) pull sustained wall-clock rate slightly below 24 fps except on GoDepthV2S (25.68 wall fps).
