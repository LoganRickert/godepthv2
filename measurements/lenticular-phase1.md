# Phase 1 hardware test and quantization research

## Hardware test

See the [streamer setup](../go-realtime-streaming/README.md#jpeg-profiles-for-hardware-testing). Standard JPEG remains the default. Custom tables only works with the existing listener. Full alignment uses type 4 packets with signed blue and red offsets and requires the updated listener. No device was accessed or changed in this study.

Start with the same clip, real display calibration, 24 FPS, depth 200, both resolutions at 100%, 33.6 Mbps, maximum quality 100 and minimum Auto. Compare each profile in separate runs. Inspect skin tones, thin vertical lines, left and right viewing extremes and wraparound at the top and bottom. Track receiver FPS, pending frames, paint time and late gaps. Verify the actual offsets shown by the GUI. Zero shifts mean custom tables only. The native inverse copy passed 32-bit and 64-bit ARM emulation on synthetic BGRX buffers with padded rows, cyclic wrap and both shift directions. There is no measured device-side timing or optical crosstalk result yet.

## One-minute host test

[Final paced run](paced-lenticular-final.json) with the actual stream render, FFmpeg video, asynchronous readback, rate control and encode threads. A local sink replaced TCP and the Go. Audio was disabled. The calibration was representative, not measured from this panel. Local benchmarking overlapped other work and is not an isolated timing study.

| Quantity | Result |
|---|---:|
| Source frames | 1,440 |
| Encoded and handed to sink | 1,438 |
| Scheduling skips / queue drops | 2 / 0 |
| Mean JPEG size | 174.97 KB |
| 99th percentile JPEG size | 201.66 KB |
| 99th percentile sum of 24 consecutive JPEGs | 34.60 Mbit |
| Encode time p50 / p95 / p99 | 21.78 / 26.55 / 30.93 ms |
| Peak Python host working set | 1,268 MiB |
| Mean Huffman header bytes | 319 |

Peak memory excludes the FFmpeg subprocess and GPU allocations. The 24-frame statistic estimates peak one-second demand at 24 FPS. It is not measured network throughput. Entirely removing Huffman headers would save about 0.18% here. Reusable tables would need to justify themselves on encoder time or entropy efficiency. The [earlier run](paced-lenticular.json) started at quality 35. The final app starts custom profiles at min(35, round(video Mbps / 1.6)), subject to the manual limits. This heuristic was informed by the offline sweep. It is not a bandwidth guarantee.

## Dataset expansion

The [3,000-frame sweep](lenticular-3000.csv) consists of three distinct phone/project clips, five 100-frame windows per clip, each repeated for two representative calibration settings (pitch and tilt 234/-0.268 and 217/+0.32). These are 1,500 source samples and 3,000 encoded evaluations, not 30 unique videos. The normal depth range is 0 to 200. For the 300 stress case only, the benchmark multiplies depth-200 disparity by 1.5. Depth, content window and budget vary together. The six budgets rotate across runs rather than forming a full factorial comparison.

The old quality-35 initialization overshot the mean 137.5 KB target. Average payload was 152.46 KB including cold starts and 138.42 KB after excluding the first second of each window. The overall p99 size was 349.29 KB, falling to 226.80 KB after that warm-up. This triggered the custom starting-quality change. Across all frames median encode time was 22.96 ms and local TurboJPEG decode plus BGRX-to-BGR copy was 12.88 ms. These are PC times.

A separate [1,440-frame continuous source sequence](lenticular-60s.csv) at depth 200 and 175 KB averaged 175.44 KB. Median encode was 24.53 ms and PC decode with conversion was 13.24 ms. This offline pass sampled 16 x 16 cells every 64 pixels for panel PSNR, angular error and temporal error. The mean values were 30.76 dB, 3.10 and 7.07 respectively. Neither offline run models TCP backpressure. The continuous sequence overlaps the sweep.

## Automatic coefficient optimization

[coordinate_trial.py](coordinate_trial.py) performs a deterministic randomized-order coordinate descent pass over all 128 individual JPEG divisors. It tries 0.7x and 1.4x for each against the current profile. Training used 24 pairs of 80 x 80 patches packed on MCU boundaries from IMG_1228 and IMG_7467. The objective at quality 14, 21 and 32 averages five times natural log of payload bytes minus panel PSNR plus angular error plus 0.1 times temporal error. These weights are heuristic. Training used OpenCV decode, while validation used local fast TurboJPEG. The first frame has no temporal penalty. Mosaic boundaries and using tiny patches are limitations.

Temporal error is RMS change in signed reconstruction error at fixed panel locations between consecutive frames. It is a proxy for flicker that can also capture motion. Angular error is the view-bin metric described in [the earlier study](lenticular-study.md). Lower values are better for both.

The [candidate](coordinate-trial.json) changed 46 coefficients. The objective fell from 16.103 to 15.439. Held-out evaluation used four consecutive frames at each of four positions and depths on the third clip, which was excluded from this coordinate search but used in prior Phase 1 research. Each frame was evaluated at six matched byte ceilings, for 96 paired comparisons on 16 distinct frames. [All measurements](coordinate-trial.csv) are available.

| Ceiling KB | PSNR, Phase 1 / candidate | Angular, Phase 1 / candidate | Temporal, Phase 1 / candidate |
|---|---:|---:|---:|
| 75 | 28.19 / 28.33 | 4.62 / 4.35 | 10.96 / 10.94 |
| 100 | 29.34 / 29.46 | 4.07 / 3.85 | 9.85 / 9.74 |
| 125 | 30.25 / 30.30 | 3.68 / 3.49 | 8.99 / 8.86 |
| 150 | 30.96 / 30.99 | 3.39 / 3.24 | 8.34 / 8.22 |
| 175 | 31.54 / 31.56 | 3.15 / 3.03 | 7.71 / 7.74 |
| 200 | 32.01 / 32.04 | 2.98 / 2.87 | 7.25 / 7.26 |

Across all budgets, angular error fell from 3.650 to 3.471 with mean payload increasing from 133.50 to 134.10 KB. At 175 KB the candidate averaged 171.53 KB against 171.67 KB for Phase 1. These are small, preliminary gains. Keep Phase 1 in the app until testing more independent clips and real calibrations. No adaptive profile selection, trained Huffman coding or DCT prediction is enabled.

## Reproduction

Run from the repository root in PowerShell with local clips, model, FFmpeg and a compatible TurboJPEG library. Clip paths and DLL location are examples for this workstation. Raw videos and DLL are not included. The paced command reproduces the final version. Earlier offline sweeps deliberately keep quality-35 initialization.

```powershell
go-realtime-streaming\.venv\Scripts\python.exe measurements/profile_run.py --turbojpeg 'C:\Program Files\Audacity\turbojpeg.dll' --clips ../IMG_1228.mov ../IMG_7467.mov ../Random_Ass_Promo_Reel.mov --csv measurements/lenticular-3000.csv
if ($LASTEXITCODE -eq 0) { go-realtime-streaming\.venv\Scripts\python.exe measurements/profile_run.py --turbojpeg 'C:\Program Files\Audacity\turbojpeg.dll' --clips ../IMG_7467.mov --continuous --csv measurements/lenticular-60s.csv }
go-realtime-streaming\.venv\Scripts\python.exe measurements/coordinate_trial.py --turbojpeg 'C:\Program Files\Audacity\turbojpeg.dll' --train ../IMG_1228.mov ../IMG_7467.mov --test ../Random_Ass_Promo_Reel.mov
go-realtime-streaming\.venv\Scripts\python.exe measurements/paced_lenticular.py ../IMG_7467.mov --output measurements/paced-lenticular-final
```

