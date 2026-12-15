# Temporal compression for full-resolution Go weaves

## Decision

Prototype independent JPEG updates to fixed panel tiles first. They can reuse the existing four parallel JPEG decoders. Decode one packed update per frame, then apply the tiles in frame order to a persistent framebuffer. Compare this against JPEG prediction errors as a second candidate. Keep full frames for high motion, resynchronization and scene cuts. Preserve 1440 x 2560 pixel coordinates throughout.

## Offline experiment

Run `.venv\Scripts\python.exe ..\measurements\temporal_probe.py` from go-realtime-streaming. The script uses the existing model and two crops of repository figures. Each synthetic sequence has 24 frames, with either a cyclic horizontal shift inside a 64 x 64 patch or a cyclic pan of one source pixel per frame. Depth is 200, JPEG quality is 60, chroma is 4:2:0, and representative weave parameters are pitch 234, tilt -0.268 and center 0.3076. These are illustrative settings, not a measurement of a specific panel.

Mean decimal KB per frame including the first full frame. At 24 FPS the default 38.4 Mbps video budget is 200 KB. Numbers omit audio and transport headers.

| Input | Full JPEG | Tile updates | Stabilized tiles | JPEG residual | Stabilized residual | Shifted residual (12, 2) |
|---|---:|---:|---:|---:|---:|---:|
| Sensor crop, local | 286 | 185 | 124 | 138 | 119 | - |
| Street crop, local | 251 | 205 | 167 | 185 | 170 | - |
| Sensor crop, pan | 297 | 272 | 272 | 289 | 289 | 249 |
| Street crop, pan | 241 | 212 | 212 | 241 | 241 | 228 |

- **Tiles.** Split into 45 x 80 blocks of 32 x 32 pixels. Compare against each tile's last transmitted source. Refresh if mean absolute channel change exceeds 2 or any channel changes by more than 48. Pack updates into a JPEG atlas padded to 45 tiles per row. Include a 450-byte bitmap. Tile results estimate bytes only. They do not measure seam artifacts, stale pixels or decoded quality.
- **Stabilization.** Hold the previous disparity wherever all input channels changed by at most two levels and disparity moved less than 0.20 source pixels. This changes rendering and can delay genuine depth changes. A live version should expire stale holds and reset on cuts or control changes. It did little for pans.
- **Residual.** Predict from the last reconstructed image, add a bias of 128 to the difference, saturate to 8 bits, JPEG encode, decode locally and add back to the prediction. Send a full frame if smaller. Saturation can clip large changes. The host used OpenCV decoding, which may differ from the Go's fast TurboJPEG flags. Exact matched decoding or independent refresh is important to avoid drift.
- **Quality.** Mean per-frame panel RGB PSNR on local motion was 28.18 vs 28.24 dB and 28.10 vs 28.07 dB for original JPEG vs unshifted residual, without stabilization. On pans the shifted predictor lost 0.77 and 0.22 dB respectively. PSNR does not measure angular crosstalk or perceived depth.
- **Direction.** Disparity offsets are horizontal, but the shader uses both axes to select a view. With top-origin panel coordinates and no image flips, phase displacement in cycles is pitch times (dx/1440 - tilt times dy/2560). For this test (12, 2) gives 1.999 cycles, close to the same view, while (10, 0) gives 1.625 cycles. The latter reverted to full JPEG on both pans. Use the actual calibration and subpixel offsets when generating candidate vectors. Cyclic wrap was used only for synthetic pans. Refresh exposed edges on real footage.

## Transport and validation

An update must name its reference frame. Drop work before committing the reference, or force a new keyframe after skipped dependencies. A receiver can skip presenting a late update only if it still applies the update to reference state. Decode independent JPEG payloads in parallel, commit in order and refresh periodically. Compare total throughput including refresh and bitmap overhead, paint gaps, tile-edge flicker, angular separation and frame-time tails on actual hardware. The probe tries multiple encodes per frame and has no real-time or device performance claim.

## Research context

- [RFB protocol, rectangles and CopyRect](https://www.rfc-editor.org/rfc/rfc6143.html) gives a practical precedent for retaining framebuffer state.
- [Predictive video coding and drift](https://escholarship.org/uc/item/3gz7169f) discusses reference dependencies.
- [Temporal consistency in video depth](https://openaccess.thecvf.com/content/ICCV2021W/PBDL/papers/Li_Enforcing_Temporal_Consistency_in_Video_Depth_Estimation_ICCVW_2021_paper.pdf) explains why independent depth estimates can change even on static content.
- [Approximate 5-D DCT](https://www.mdpi.com/2079-9268/15/1/2) and [viewpoint-disparity coding](https://pubmed.ncbi.nlm.nih.gov/41845729/) study multi-view representations. Their compression figures cannot be applied directly to a single woven panel raster.
- [Earlier Go receiver measurements](looking-glass-stream.md) cover different JPEG settings and hardware decoder attempts.
