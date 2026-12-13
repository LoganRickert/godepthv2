# Release Weights

Every file in this folder is an inference-only checkpoint or compiled deployment artifact trained from random initialization on the 64,000-image Megalith-10M public split (`splits/public.json`). No shipped checkpoint loads, fine-tunes, or folds in ImageNet-pretrained weights or any non-commercial teacher checkpoint.

All students are distilled from **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0). The released weight files are distributed under the repository's Apache License, Version 2.0, retaining the Apache-2.0 attribution for Depth Anything V2 Small in `../NOTICE.md`.

## Files

| File | Arch | Epoch | Parameters | MACs | Output Grid | Size (bytes) | SHA-256 (prefix) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `godepth-v2.pt` | `v2` | 43 | 1,570,865 | 437.4M | 128 x 88 | 6,460,301 | `b99e32642a531195` |
| `godepth-v2.onnx` | `v2` | 43 | 1,570,865 | 437.4M | 128 x 88 | 6,274,829 | `e5004ef80246d127` |
| `godepth-v2.espdl` | `v2` (`w8a8`) | 43 | 1,570,865 | 437.4M | 128 x 88 | 1,815,824 | `82db6b1a9be66817` |
| `godepth-v2m.pt` | `v2m` | 50 | 1,195,713 | 220.2M | 128 x 88 | 4,924,975 | `207b34d0e8015708` |
| `godepth-v2m.onnx` | `v2m` (4-group split) | 50 | 1,195,713 | 220.2M | 128 x 88 | 4,790,519 | `0ccec9029f98c844` |
| `godepth-v2m-split.espdl` | `v2m` (4-group `w8a8`) | 50 | 1,195,713 | 220.2M | 128 x 88 | 1,294,256 | `c3633505c75838a1` |
| `godepth-v2s.pt` | `v2s` | 50 | 568,441 | 89.1M | 64 x 44 | 2,382,927 | `a6ce35aa240123d2` |

## Notes

- **PyTorch files (`.pt`)**: Saved with `weights_only=True`-compatible state dicts containing only tensor weights and provenance metadata (`arch`, `epoch`, `params`, `macs`, `teacher`, `init`, `license`). Optimizer state and local filesystem paths are removed. Forward passes match the training checkpoints to zero maximum absolute difference and match the static FP32 ONNX exports within 1e-6.
- **GoDepthV2 (`godepth-v2.espdl`)**: Post-training `w8a8` quantization exported for ESP-DL on ESP32-S3, calibrated on 32 stratified center windows from `train_64k`. The camera firmware in `../camera/` embeds this exact file.
- **GoDepthV2M (`godepth-v2m.onnx`, `godepth-v2m-split.espdl`)**: The 768-channel `s5b` depthwise convolution has a 179:1 per-channel weight ratio that collapses under a single per-tensor INT8 scale. Partitioning those 768 channels into four magnitude groups of widths `(454, 304, 8, 2)` preserves the exact FP32 function (max absolute error `< 6e-7`) while restoring INT8 parity (`godepth-v2m-split.espdl`). The failed unsplit and bias-shift quantization artifacts are not shipped; their behavior is documented in `../measurements/quantization-and-board.md`.
- **GoDepthV2S (`godepth-v2s.pt`)**: Smaller half-rate student (`64 x 44` head, bilinear-upsampled to `256 x 176`) used in the host live-weave experiments (`../measurements/host-weave.md` and `../measurements/looking-glass-stream.md`).
- **Excluded checkpoints**: ImageNet-pretrained encoder comparisons, intermediate epochs, and earlier single-stage experiments are excluded from this release directory.
