# Aggregate Parallax and Orientation-Prior Probe

## View-Synthesis Mechanism

In horizontal lenticular view synthesis (`src/godepthv2/preview.py`), each pixel is displaced horizontally across the view fan (`beta in [-1, +1]`) in proportion to shaped disparity derived from the predicted depth map. Evaluating disparity shaping and back-to-front scanline splatting directly measures how depth errors affect synthesized extreme views (`140 x 256` central tiles at `beta = -1, +1`), rather than relying solely on pixelwise depth error.

Across all 1,000 Megalith-10M curve holdout photographs and the 94 frozen strong-edge scenes, each student's extreme-view tiles were compared against extreme-view tiles rendered from the Depth Anything V2 Small teacher depth map:

| Model | Shift Error px (Mean / Median) | View L1 (/255) | View PSNR (dB) | 94-Scene Parallax Retention (Median [IQR]) |
| --- | --- | ---: | ---: | --- |
| Flat baseline (zero parallax) | 4.38 / 4.30 | 16.11 | 18.84 | 0.0% [0.0 - 0.0%] |
| GoDepthV1 (SSI, 4k) | 3.11 / 2.72 | 14.30 | 19.94 | 4.8% [1.5 - 10.7%] |
| GoDepthV1 + Anchor (64k) | 1.92 / 1.59 | 10.57 | 22.02 | 72.3% [53.1 - 97.5%] |
| GoDepthV2S (FP32) | 1.89 / 1.55 | 10.51 | 22.01 | 71.4% [50.7 - 91.3%] |
| GoDepthV2M (FP32) | 1.72 / 1.36 | 9.84 | 22.46 | 76.8% [61.1 - 98.2%] |
| GoDepthV2M (4-Group INT8) | 2.00 / 1.69 | 10.89 | 21.70 | 83.2% [64.8 - 114.5%] |
| GoDepthV2 (FP32) | 1.60 / 1.30 | 9.40 | 22.77 | 80.7% [65.1 - 97.0%] |
| GoDepthV2 (INT8) | 1.85 / 1.55 | 10.23 | 22.14 | 85.5% [67.4 - 101.5%] |

Under SSI training, GoDepthV1 retains a median of 4.8% of teacher foreground-to-background parallax and sits only 1.10 dB above a flat zero-parallax plane. Switching to the anchored loss lifts GoDepthV2 FP32 to 22.77 dB PSNR (+2.83 dB over SSI) and 80.7% median strong-edge parallax retention. Both deployed INT8 graphs stay within 0.63-0.76 dB PSNR of float32 (22.14 dB for GoDepthV2 INT8; 21.70 dB for 4-group-split GoDepthV2M INT8). On the held-out street crowd reference profile (row 190), GoDepthV2 recovers 11.77 px of the teacher's 14.21 px extreme-view separation (83%), versus 6.34 px for GoDepthV1; on the 6-pixel-wide shoreline silhouette (row 124), it overshoots a subtle 0.04 teacher step (0.96 px) to 2.17 px.

## Orientation-Prior and Handheld Tilt Probe

On a flat mid-gray input image, zero-padded convolutions leak border coordinates into deep feature maps, producing a strong vertical row correlation (`+0.948` for GoDepthV2 epoch 43; `+0.897` for GoDepthV2M epoch 50; `-0.806` for published FastDepth; `-0.136` for the ViT-S/14 teacher). Consequently, GoDepthV2 does not pass a blank-input row-bias gate.

To distinguish textureless border leakage from upright scene behavior, Depth Anything V2 Small, GoDepthV2, GoDepthV2M, and FastDepth were compared across 200 stratified curve holdout photographs (the 100 highest and 100 lowest teacher row-variance-share scenes) and under handheld camera roll (`+/-8 deg` and `+/-15 deg`, rotated prior to center cropping and unrotated on the valid interior mask):

| Probe (200 Stratified Scenes) | Teacher | GoDepthV2 | GoDepthV2M | FastDepth |
| --- | ---: | ---: | ---: | ---: |
| Blank mid-gray rho vs. row | -0.136 | +0.948 | +0.897 | -0.806 |
| Horizon (100): row variance share | 0.986 | 0.962 | 0.963 | 0.732 |
| Horizon (100): vertical flip-back rho | +0.510 | -0.567 | -0.646 | -0.282 |
| Non-horizon (100): row variance share | 0.166 | 0.287 | 0.304 | 0.446 |
| Non-horizon (100): vertical flip-back rho | +0.862 | +0.540 | +0.446 | -0.191 |
| Handheld tilt +/-8 deg rho | 0.970 | 0.953 | 0.948 | 0.833 |
| Handheld tilt +/-15 deg rho | 0.965 | 0.926 | 0.912 | 0.703 |

On real scenes, GoDepthV2's row-variance share tracks scene geometry: 0.962 on horizon scenes and 0.287 on non-horizon close-up or indoor scenes. On inverted non-horizon scenes, GoDepthV2 maintains positive flip-back agreement (`+0.540` mean, `+0.596` median), whereas inverted horizon scenes trigger the upright sky-above-ground prior (`-0.567`). Under handheld tilt, GoDepthV2 retains 0.953 Spearman at `+/-8 deg` (MAE 0.033) and 0.926 at `+/-15 deg` (MAE 0.049), showing that the operating domain is upright handheld or mounted photography rather than upside-down cameras.
