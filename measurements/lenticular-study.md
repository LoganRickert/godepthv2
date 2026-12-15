# Woven JPEG rate–distortion study

This is an offline comparison. No sender, packet format or Go receiver was changed. The KB ceilings are decimal JPEG payload sizes. Audio, framing, transport overhead and keyframe metadata are excluded.

## Results

Each table entry is **mean panel PSNR in dB / mean angular error** at the indicated byte ceiling. Higher PSNR and lower angular error are better. See [the summary CSV](lenticular-summary.csv) for actual bytes, mean squared error, mean quality number, frame counts and prediction use.

| Method | 100 KB | 125 KB | 150 KB | 175 KB | 200 KB |
|---|---:|---:|---:|---:|---:|
| Ordinary 4:2:0 | 26.94 / 7.23 | 27.51 / 7.07 | 27.84 / 6.91 | 28.13 / 6.76 | 28.35 / 6.63 |
| Ordinary 4:4:4 | 26.34 / 7.15 | 27.18 / 6.92 | 27.85 / 6.67 | 28.28 / 6.48 | 28.63 / 6.29 |
| Aligned 4:2:0 | 27.26 / 6.20 | 28.01 / 5.82 | 28.60 / 5.41 | 29.09 / 5.01 | 29.50 / 4.68 |
| Aligned 4:4:4 | 26.59 / 6.47 | 27.56 / 6.10 | 28.30 / 5.73 | 28.91 / 5.36 | 29.42 / 4.99 |
| Aligned 4:2:2 | 27.13 / 6.30 | 27.94 / 5.92 | 28.53 / 5.55 | 29.04 / 5.13 | 29.46 / 4.78 |
| Direct RGB | 25.48 / 6.65 | 26.30 / 6.50 | 27.12 / 6.35 | 27.67 / 6.19 | 28.18 / 6.04 |
| Aligned 4:2:0, default Huffman | 25.43 / 6.74 | 27.06 / 6.28 | 27.95 / 5.85 | 28.55 / 5.47 | 29.07 / 5.04 |
| Ordinary 4:2:0, custom tables | 27.17 / 6.88 | 27.70 / 6.70 | 28.08 / 6.55 | 28.37 / 6.41 | 28.60 / 6.29 |
| Aligned 4:2:0, custom tables | 27.71 / 4.99 | 28.46 / 4.54 | 29.06 / 4.18 | 29.59 / 3.89 | 30.04 / 3.67 |
| Aligned 4:2:0, phase permutation | 26.97 / 5.38 | 27.52 / 4.97 | 27.88 / 4.66 | 28.20 / 4.38 | 28.48 / 4.15 |
| Aligned 4:2:0, temporal | 27.93 / 5.81 | 28.68 / 5.32 | 29.25 / 4.86 | 29.73 / 4.47 | 30.13 / 4.16 |
| Aligned 4:2:0, custom and temporal | 28.36 / 4.54 | 29.10 / 4.13 | 29.70 / 3.81 | 30.21 / 3.56 | 30.63 / 3.39 |

## Interpretation

1. **Test aligned 4:2:0 and custom tables at 175 KB first.** Mean payload was 170.34 KB, or 32.70 Mbps at 24 FPS. Relative to ordinary 4:2:0 at the same ceiling, average panel PSNR rose 1.46 dB, pooled MSE fell 27.0% and angular error fell 42.5%. Even the 150 KB version outscored ordinary 4:2:0 at 200 KB on both metrics. Six of 18 frames at each of 150 and 175 KB used quality below 15, so the current Auto floor would limit rate control. Adjust the floor for this profile before comparing live behavior.
2. **Chroma subsampling worked with alignment.** Among aligned standard-table configurations, 4:2:0 led 4:2:2 and 4:4:4 in both metrics at all five ceilings. Direct RGB had coarse byte steps and often left capacity unused. The phase permutation improved angular error versus simple alignment but lost PSNR. Default Huffman codes also lost quality against optimized tables at the same ceilings.
3. **Custom tables helped independently.** At 175 KB without alignment, changing only the embedded tables improved PSNR by 0.25 dB and reduced angular error by about 5%. This is the only proposed spatial change here that can be tested directly with the unchanged Go display pipeline.
4. **Temporal prediction added a further gain.** At 175 KB the combined variant selected residuals on 13 of the 15 eligible frames. Compared with ordinary JPEG, pooled MSE fell from 120.02 to 74.37 and angular error from 6.76 to 3.56. Treat this as an offline opportunity pending a real-time implementation.

## Experiment design

- Host renderer and released GoDepthV2 checkpoint, depth 200, default easing and auto focus, full 1440 x 2560 panel. Representative pitch 234, tilt -0.268 and center 0.3076, no flips or cell table. These are illustrative settings, not an individual Go calibration.
- Tune on one frame each from three source clips at 150 and 175 KB. Test on six consecutive 24 FPS samples per clip from different timestamps, 18 frames per budget per method. The clips are shared between tuning and testing. Consecutive frames are correlated. These short excerpts cannot establish broad generalization, actual 24 FPS throughput or long-term drift.
- Sweep 15 calibration-guided offsets, including asymmetric red/blue shifts, then 22 quantization profiles including standard. Select using a heuristic score of mean panel PSNR minus mean angular error in intensity levels. This weight is an engineering choice. The winning offset moves blue down two rows and red up two, with green fixed. The closest asymmetric alternative trailed by 0.13 score units. The top two table scores differed by only 0.004. Treat flat luminance as a promising family, not a precisely established optimum.
- Shift channels cyclically and reverse the operation after JPEG decoding. Each transform is checked for exact reconstruction on the first frame of each window with JPEG bypassed. The 8 x 8 phase variant sorts each aligned block by relative lenticular phase and reverses the permutation at decode.
- Pillow writes baseline JPEG and the benchmark verifies JPEG component IDs or subsampling factors and any custom DQT entries. Direct RGB uses RGB components at 4:4:4. Others use YCbCr. All use optimized Huffman coding except the explicitly unoptimized control. Existing live encoding uses OpenCV with optimized Huffman tables by default and may disable optimization under CPU pressure.
- Binary search over integer quality 1–100 per frame, reusing previously encoded candidates across budgets. This is an offline approximation since byte size can be nonmonotonic. A quality-1 image exceeding the ceiling is marked as a miss and excluded from that row's averages. The decoder uses local TurboJPEG in BGRX mode with FASTDCT and FASTUPSAMPLE as on the Go. Encoding performance, ARM decode cost, transfer rates, seam visibility and perceived stereo depth require separate tests.
- The angular proxy uses the actual shader's view-ID map. For each color channel in each 16 x 16 cell, average signed reconstruction errors over eight angular bins. Report the root mean square of differences between neighboring bin averages. It is sensitive to view-dependent damage and can miss common-mode errors. It is not a measurement of optical crosstalk. Panel PSNR is averaged in dB. Mean MSE in the summary is computed per frame and then averaged.
- Temporal rows start each six-frame window with a full frame. For each following frame and byte ceiling, form an 8-bit clipped residual around 128 from the previous reconstruction in aligned space. Compare a full JPEG and a residual JPEG under the same limit. Decode both and select using the same PSNR-minus-angular heuristic. These are optimistic offline choices. A live implementation would need bit-matched references, sequencing, refresh, frame-drop recovery and a way to avoid two expensive searches. No temporal stabilization was added here.

## Table recipe

The selected luma quantizer uses `16 * (standard_luma / 16) ** 0.15`. Chroma uses `0.6 * standard_chroma`. Apply the ordinary integer JPEG quality scale, round, then clamp each divisor to 1–255. The encoder starts with the floating point recipe for every quality. The [parameter file](lenticular-params.json) contains the rounded Q50 example in natural row order and the offsets. Reusing that already rounded table at other scales will produce slightly different entries. No decoder-side custom table logic is required, but channel realignment still requires receiver support.

## Reproduction

Use the host environment with Pillow 13.0.0, the existing renderer dependencies and a local TurboJPEG library. Run from the repository root. The local source videos are not included. Adapt paths as needed.

```powershell
go-realtime-streaming\.venv\Scripts\python.exe measurements/lenticular_probe.py --turbojpeg 'C:\Program Files\Audacity\turbojpeg.dll' --tune --clip pan ../IMG_7467.mov 2280 --clip rotation ../Random_Ass_Promo_Reel.mov 408 --clip mixed ../IMG_1228.mov 122 --csv measurements/lenticular-tuning.csv
go-realtime-streaming\.venv\Scripts\python.exe measurements/lenticular_probe.py --turbojpeg 'C:\Program Files\Audacity\turbojpeg.dll' --clip pan ../IMG_7467.mov 1824 --clip rotation ../Random_Ass_Promo_Reel.mov 272 --clip mixed ../IMG_1228.mov 366 --csv measurements/lenticular-eval.csv
```

[Benchmark code](lenticular_probe.py) · [Tuning data](lenticular-tuning.csv) · [Evaluation data](lenticular-eval.csv) · [Prior work and metric definition](spatial-probe.md)

