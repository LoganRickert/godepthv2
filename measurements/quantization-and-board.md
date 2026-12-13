# ESP32-S3 Profiling and Depthwise Quantization Repair

## Memory and Bandwidth Mechanism

On an ESP32-S3-CAM with 8.00 MiB of octal PSRAM clocked at 80 MHz, wall-clock inference latency is determined as much by activation traffic over the external memory bus as by multiply-accumulate count. Across GoDepthV2's 12 stages, the four stages operating on `128 x 88` feature maps (`stem`, `s1`, `up1`, `head`) account for 326 ms (36% of single-core forward time) while performing only 77M MACs (18% of arithmetic). The `stem` stage alone takes 98 ms (11.0% of runtime) for 7.3M MACs (1.7%), and `up1` takes 122 ms (13.6%) for 10.0% of MACs. Because both cores contend on the same octal PSRAM bus, enabling dual-core execution in ESP-DL trims GoDepthV2 warm `model->run()` latency by only 84 ms (from 894.6 ms to 810.9 ms, a 9.4% reduction).

Moving early processing to stride 4 and shrinking the final `128 x 88` decoder lift to 16 channels in GoDepthV2M cuts single-core latency by 59% (366.8 ms for the accurate 4-group split graph). Stopping the decoder at `64 x 44` in GoDepthV2S removes all `128 x 88` feature maps and reaches 161.2 ms single-core (148.7 ms dual-core).

## On-Device Measurements

| Exported Graph | Size (KB) | MACs | 1-Core (ms) | 2-Core (ms) | Curve MAE (FP32 / INT8) | Board Parity (MAE) | Status |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| GoDepthV1 (170k, pipeline) | 215 | 111M | 514 | --- | 0.187 / --- | 0.004 | Superseded |
| GoDepthV2 (ep. 43, w8a8) | 1,773 | 437M | 894.6 | 810.9 | 0.104 / 0.116 | 0.020 | Released (`weights/godepth-v2.espdl`) |
| GoDepthV2M (shift-repair) | 1,393 | 220M | 357.7 | 328.7 | 0.109 / --- | 0.197 - 0.274 | Broken depth maps (omitted) |
| GoDepthV2M (4-group split) | 1,264 | 220M | 366.8 | --- | 0.109 / 0.127 | 0.0001 - 0.0055 | Released (`weights/godepth-v2m-split.espdl`) |
| GoDepthV2S (1-ep. graph) | 755 | 89M | 161.2 | 148.7 | 0.164 / --- | 0.0010 | Graph timing only |

Notes:
- The released GoDepthV2 `w8a8` file was calibrated on 32 stratified center windows from `train_64k`.
- GoDepthV2 adds 52 ms for RGB input quantization and 36 ms for the bilinear lift to `176 x 256`. With GoDepthV2 loaded alongside the camera buffer, 1.22 MiB of PSRAM heap remains free.
- In an end-to-end UXGA (`1600 x 1200`) camera capture check on the board, JPEG decode and crop took 2.36 s and GoDepthV2 inference took 0.99 s.
- GoDepthV2S board timing (161.2 ms single-core, 148.7 ms dual-core) used a 1-epoch scratch export of the identical graph topology; the epoch-50 GoDepthV2S checkpoint (FP32 MAE 0.116) has not been re-exported and re-timed on silicon.

## Per-Tensor Depthwise Collapse and 4-Group Repair

ESP-DL uses per-tensor quantization on ESP32-S3, assigning a single 8-bit scale across all channels of a convolution. After BatchNorm folding into GoDepthV2M's 768-channel bottleneck depthwise convolution (`s5b`), the largest channel weight exceeds the median channel weight by 179x. Sharing one scale across that dynamic range yields a negative shift exponent (`output_exponent - input0_exponent - input1_exponent < 0`), which ESP-DL rejects because the kernel implements only right shifts.

Raising the offending output exponent from -4 to -2 (*Shift-Repair*) let the model run in 357.7 ms, but severely corrupted predictions on silicon: MAE against float32 climbed to 0.197 on the street scene, 0.274 on dancers, and 0.258 on dark opening (Spearman -0.65). That broken artifact is excluded from `weights/`.

Grouping the 768 folded depthwise channels into four magnitude bands with a 4x maximum-to-minimum ratio partitions `s5b` into four parallel branches of widths `(454, 304, 8, 2)`, each paired with its corresponding slice of the `1 x 1` expand weights and reassembled by an index gather (`src/godepthv2/variants.py:split_v2m_depthwise`, `tools/split_v2m_export.py`). The 2-channel branch's expand exponent is adjusted from -27 to -17 so every rescale shifts right. In FP32, this 4-group split matches the unsplit checkpoint within `6e-7` max absolute difference without retraining.

On the ESP32-S3-CAM, the resulting 1.26 MB `weights/godepth-v2m-split.espdl` graph runs in 366.8 ms warm (369 ms cold, 9 ms slower than the broken graph) and matches the host ESP-PPQ INT8 simulator within `0.00007 - 0.00008` MAE on the street, dancers, and dark-opening reference scenes (`0.0001 - 0.0055` across all seven reference scenes). On the full 1,000-photo curve holdout, the host-side post-training quantization gap is `+0.0181` MAE (0.1272 INT8 vs. 0.1091 FP32, Spearman 0.825, 8 inversions, 51.2% frozen half-contrast).
