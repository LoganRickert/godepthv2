# Woven video compression experiments

## Decision

Test reversible channel alignment on the Go first. It kept the panel grid intact and improved both measured errors at the same byte ceiling in 72 paired tests. These are short offline samples. Nothing here verifies perceived depth, ghosting, ARM throughput or sustained 24 FPS. Keep a full-resolution ordinary JPEG path for comparison.

## Equal-budget test

The source clips were local project videos. Each row averages 24 frames sampled at 24 FPS. Both methods used the same frame, the same depth result, full-resolution 1440 x 2560 weaving, optimized 4:2:0 JPEG and the same 200,000-byte ceiling (38.4 Mbps at 24 FPS excluding audio and transport). An offline binary search selected a JPEG quality per frame for each method. The decoder was local TurboJPEG with the Go's fast DCT and fast chroma upsampling flags. This was not a stream to the Go.

| Window | Ordinary / aligned KB | Ordinary / aligned JPEG quality | Ordinary / aligned panel PSNR dB | Ordinary / aligned angular error |
|---|---:|---:|---:|---:|
| Pan | 197.18 / 197.77 | 38.8 / 34.8 | 30.18 / 31.32 | 5.20 / 3.41 |
| Mild rotation and motion | 195.95 / 196.01 | 20.8 / 18.4 | 24.75 / 25.74 | 9.47 / 7.22 |
| Mixed motion | 197.59 / 197.63 | 37.6 / 33.5 | 29.31 / 30.63 | 5.88 / 3.92 |
| Mean | 196.91 / 197.14 | 32.4 / 28.9 | 28.08 / 29.23 | 6.85 / 4.85 |

All 72 pairs improved in PSNR and angular error. The roughly 0.12% difference in mean bytes is due to integer quality selection. The lower quality number is a reminder that numeric JPEG quality only has meaning within a particular representation.

### Reversible channel alignment

The shader selects a different view for each channel. Color conversion and JPEG chroma subsampling then combine samples that can describe different views. For the representative calibration, the phase spacing between channels is 234/4320 cycles. Moving a row down in the top-origin output advances phase by 234 x 0.268/2560 cycles. The ratio is about 2.21 rows.

Before encoding, move blue down two rows, keep green fixed and move red up two rows. Use cyclic boundaries. After decoding, undo those shifts. This exact permutation has a tested lossless round trip when JPEG is bypassed. The same physical channel returns to the same coordinate, though JPEG still introduces distortion. Wrap boundaries can have artifacts and should be inspected separately on the panel.

The calibration is the prior probe's representative pitch 234, tilt -0.268, center 0.3076, no flips and no subpixel-cell table. Do not assume a universal offset. For a real device, draw the view-ID map using the actual shader uniforms, test a small signed row-offset search for red and blue relative to green and include zero shift. Evaluate how often channels straddle the extreme views, especially near phase wraps. Disable alignment for mappings that do not benefit. Use the full transmission resolution for the first test.

For deployment, negotiate support and communicate the offsets before sending aligned frames. The receiver can fuse the inverse permutation into its BGRX framebuffer copy using three row pointers and a native SIMD loop. Benchmark against the current copy before committing to this path. Keep the existing adaptive encoder and avoid the offline quality search in production.

### Metrics

Panel PSNR is computed over three color channels per frame and then averaged in dB. Angular error is an experimental proxy. Render constant view IDs through the actual weave shader. Within every 16 x 16 panel cell and each physical color channel, group the samples into eight ordered bins covering the 66 view IDs. Compute the mean signed reconstruction error per bin. Report RMS differences between adjacent nonempty bins. Units are 8-bit intensity levels, lower is better. This measures distortion in local changes across viewing angles. It can miss texture loss or common errors across views, and mixes some spatial variation with angular variation. It is not optical crosstalk, individual-view SSIM or an observer study.

## Spatial and hybrid block experiment

These tests used the first 12 frames of each window. The two spatial-only controls ran on the first three frames of each window. Compare them to the hybrid on that same subset. The tabulated rates include one mode byte per 32 x 32 tile and exclude container overhead. JPEG baselines here use OpenCV decoding. Compare within each experiment.

| Method | 6 levels KB | 9 levels KB | 13 levels KB |
|---|---:|---:|---:|
| Left or upper neighbor, 9 frames | 450 | 635 | 839 |
| Add calibration-selected spatial vectors, 9 frames | 452 | 637 | 841 |
| Add temporal, motion and skip, same 9 frames | 420 | 593 | 787 |
| Hybrid, all 36 frames | 413 | 585 | 777 |

The vectors selected were (6,1), (12,2), (5,8) and (5,7), ranked by phase mismatch and distance, with positive coordinates for raster-causal spatial prediction. Motion also tested their negatives. Candidates competed using a sampled absolute-difference score. A zero predictor provided independent absolute levels. Skip meant an exact match after quantization when the previous-frame predictor won. No optical flow, interpolation, subpixel motion or learned entropy contexts were used.

Uniform scalar quantization is applied before differencing. Each predictor uses reconstructed levels, so the integer residuals are exact in that domain. This avoids drift, but differs from quantizing feedback errors with a dead zone. The inverse predictor was checked on the first two frames of every window for each variant. The same quantized image is reconstructed regardless of predictor, so the predictors only affect bytes. This trial does not rule out a transform or a better feedback quantizer.

| Hybrid, 36 frames | Rice KB | Static rANS KB | Zstd level 1 KB | PSNR dB | Angular error |
|---|---:|---:|---:|---:|---:|
| 6 levels | 1477 | 413 | 659 | 25.22 | 4.09 |
| 9 levels | 1534 | 585 | 929 | 29.05 | 2.72 |
| 13 levels | 1612 | 777 | 1188 | 32.54 | 1.84 |
| Ordinary JPEG Q60 | | | 328 KB as JPEG | 29.30 | 6.06 |

Rice is an exact bit count with a 3-bit parameter per coded block, without run coding. rANS counts byte renormalizations with a 12-bit static model, dense frequency table and final state. Neither generates a production bitstream. Zstandard and JPEG bytes were actually compressed. Nine-level hybrid mode use was approximately 78.1% spatial, 15.7% temporal, 6.1% motion and 0.1% skip. The direct scalar residual approach preserved angular differences but was far too large. Per-channel quantization can also create visible banding.

## Earlier temporal ideas on real clips

These results average 12 frames per window at Q60. The first frame is independent. KB are decimal. Tile and residual variants fall back to full JPEG when that is smaller. Each stabilized variant holds disparity changes below 0.2 source pixels when RGB changes by at most two levels per channel. Metrics compare against the original unstabilized weave.

| Window | Full JPEG KB | Stabilized tiles KB | Stabilized JPEG residual KB | Tiles refreshed |
|---|---:|---:|---:|---:|
| Pan | 272 | 263 | 261 | 90% |
| Mild rotation and motion | 431 | 375 | 313 | 78% |
| Mixed motion | 281 | 199 | 172 | 58% |

Averaged across clips, ordinary JPEG was 328 KB, stabilized tiles 279 KB and stabilized JPEG residual 249 KB. Stabilization alone barely changed full JPEG bytes. Changed tiles are less useful here than in the synthetic local-motion tests. Residuals use a biased 8-bit difference, which can clip, and require matched decoder references. No on-device reference recovery or throughput was tested.

## Reproduction

Run from the repository root with the streamer's environment, Numba, OpenGL, model weights, libzstd and libturbojpeg available. Local videos are not bundled. Supply their paths and suitable local library paths. Clip identifiers refer to an optical-flow screen at 270 x 480 over ten source frames. Pan had about 13 pixels of horizontal movement. The rotation sample had only about 0.8 degrees of fitted rotation and substantial independent motion. These three short windows are not representative of all camera motion.

```powershell
$clips = @('--clip','pan','../IMG_7467.mov','1824','--clip','rotation','../Random_Ass_Promo_Reel.mov','272','--clip','mixed','../IMG_1228.mov','366')
$python = 'go-realtime-streaming/.venv/Scripts/python.exe'
& $python measurements/spatial_probe.py --zstd 'C:/Program Files/Git/mingw64/bin/libzstd.dll' @clips --csv measurements/spatial-probe.csv
& $python measurements/woven_jpeg_probe.py @clips --csv measurements/woven-jpeg.csv
& $python measurements/aligned_budget.py --turbojpeg 'C:/Program Files/Audacity/turbojpeg.dll' @clips --csv measurements/aligned-budget.csv
```

The frame-level data is in [spatial-probe.csv](spatial-probe.csv), [woven-jpeg.csv](woven-jpeg.csv) and [aligned-budget.csv](aligned-budget.csv). See [the synthetic benchmark](temporal-probe.md) for the earlier comparison.

