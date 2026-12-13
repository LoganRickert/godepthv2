# Measurements

This directory summarizes the quantitative evaluations reported in the paper alongside two repository supplements covering host lenticular weaving and network streaming. Each Markdown note states the mechanism, experimental protocol, and measured outcomes, paired with a JSON summary containing the underlying tables.

## Paper Results

- [`distillation.md`](distillation.md) ([`distillation.json`](distillation.json)) — Loss ablations, dataset scaling, GoDepthV2 family progression on the 1,000-photograph Megalith-10M curve holdout, and single-pass sealed report holdout verification.
- [`sensor-benchmarks.md`](sensor-benchmarks.md) ([`sensor-benchmarks.json`](sensor-benchmarks.json)) — Zero-shot sensor depth evaluation across NYU Depth v2, iBims-1, Middlebury 2014, and KITTI 2015 for float32 and deployed INT8 GoDepthV2 models alongside lightweight peer networks.
- [`quantization-and-board.md`](quantization-and-board.md) ([`quantization-and-board.json`](quantization-and-board.json)) — ESP32-S3 stage-by-stage profiling, latency scaling across GoDepthV2/V2M/V2S, and the 4-group depthwise split that repairs per-tensor INT8 collapse in GoDepthV2M.
- [`parallax-and-orientation.md`](parallax-and-orientation.md) ([`parallax-and-orientation.json`](parallax-and-orientation.json)) — Aggregate view-synthesis parallax across all 1,000 curve holdout photographs and 94 strong-edge scenes, plus the blank-input, horizon/non-horizon flip, and handheld tilt orientation probe.

## Repository Supplements

These two notes document the host synthesis and streaming measurements associated with `src/godepthv2/` and `tools/stream_sender.py`:

- [`host-weave.md`](host-weave.md) ([`host-weave.json`](host-weave.json)) — Host GPU/CPU frame timings for 66-view splatting, quilt packing, and 1440 x 2560 lenticular weaving on a portrait phone clip.
- [`looking-glass-stream.md`](looking-glass-stream.md) ([`looking-glass-stream.json`](looking-glass-stream.json)) — Looking Glass Go (1440 x 2560 panel, four Cortex-A53 cores) decode benchmarks and live TCP streaming rates using 4:4:4 JPEG over the `LKG1` packet format.
