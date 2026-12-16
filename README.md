# GoDepthV2: Boundary-Preserving Monocular Depth Distillation on a Microcontroller

Repository: [github.com/LoganRickert/godepthv2](https://github.com/LoganRickert/godepthv2)

Monocular depth estimation predicts the relative distance of objects within a scene. Deploying depth estimation models on resource-constrained microcontrollers presents a challenge, as smaller neural networks often struggle to preserve depth differences between foreground objects and their surroundings. This paper introduces GoDepthV2, a lightweight neural network trained through knowledge distillation from Depth Anything V2 Small. A modified training objective emphasizes the magnitude and direction of depth changes at object boundaries, improving foreground separation without substantially increasing computational requirements. Running on an ESP32-S3 with 8 MB of PSRAM, GoDepthV2 produces a depth map in under one second and retains a median of 80.7% of the teacher model's foreground-to-background parallax separation. Evaluation across four public depth benchmarks shows that GoDepthV2 achieves higher average rank correlation than three existing lightweight depth networks.

**Paper:** [GoDepthV2: Boundary-Preserving Monocular Depth Distillation on a Microcontroller (PDF)](GoDepthV2%20-%20Boundary-Preserving%20Monocular%20Depth%20Distillation%20on%20a%20Microcontroller.pdf)

**Blog Post:** [Teaching a Microcontroller to See in 3D](https://medium.com/@loganrickert/teaching-a-microcontroller-to-see-in-3d-af0f70a40031)

**Demo:** [huggingface.co/spaces/loganrickert/GoDepthV2](https://huggingface.co/spaces/loganrickert/GoDepthV2)

![A dancer with one arm raised, the large teacher model’s depth map, and GoDepthV2. Bright is near.](paper/final-figures/readme_teaser.png)

*The teacher, Depth Anything V2 Small, and GoDepthV2 on the same photograph. Yellow is nearer.*

## Quick Start

Install the package in a Python 3.11+ environment. The `weave` extra installs Cython and Numba. Cython compiles `godepthv2.cy_views` from `src/godepthv2/cy_views.pyx` during that install. Without Cython the package still installs, and the crop and flip path stays in Python. Numba speeds up the 66-view splat.

```bash
pip install -e ".[weave]"
pip install -e ./go-realtime-streaming
```

The second install is the Looking Glass Go streamer. Still and video quilts call that package, so a change to its crop, depth, or weave shows up in these commands too.

Run depth on a photo of any size. `--resize` scales the photo so it covers the 176×256 network window, then center-crops it. A wide photo loses the sides. A tall photo loses the top and bottom. Nothing is stretched.

```bash
python tools/infer.py --resize --checkpoint weights/godepth-v2.pt --input photo.jpg --output out/
```

Write one 1440×2560 quilt for the Go. Calibration, zoom, and the other weave controls can live in `go-realtime-streaming/.env` or be passed as flags. Flags win.

```bash
python -m go_realtime_streaming.export photo.jpg --output quilt.png
```

Write a quilt video the same way. Every source frame is woven at 1440×2304, the size the Go's video player scales onto the panel, at the source frame rate. The source audio is copied onto the output when the file has an audio track. The video is H.264 at CRF 23. Pass `--crf` to change it. Lower is sharper. A still, and the live JPEG stream, stay at 1440×2560. `ffmpeg` must be on `PATH`.

```bash
python -m go_realtime_streaming.export clip.mp4 --output quilt.mp4
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

All released weights in `weights/` were trained from random initialization using pseudo-labels and intermediate feature targets from Depth Anything V2 Small (Apache-2.0). No released checkpoint loads or fine-tunes ImageNet-pretrained weights or any non-commercial checkpoint. See `NOTICE.md` for attribution and licensing details.

## Stream to a Looking Glass Go

The [realtime streamer](go-realtime-streaming/README.md) converts local videos or live browser video into holographic frames on your computer. It sends the frames and stereo audio to a [listener on the Go](go-realtime-streaming/go/README.md).

For YouTube and other compatible sites, install the [Chrome or Edge extension](go-realtime-streaming/browser-extension/README.md). Select your Go in the desktop app and check **Browser Cast**. Once the app shows **Cast ready**, click the extension icon to start or stop playback on the Go. Leave the box checked to cast again at any time. The extension has its own controls, separate from the browser's Google Cast device list.

## Figures

The remaining figures are the ones from the paper. Brighter depth is nearer unless a caption says otherwise.

![Architecture diagrams for GoDepthV2, GoDepthV2M, and GoDepthV2S.](paper/final-figures/fig02_architecture.png)

*GoDepthV2, GoDepthV2M, and GoDepthV2S. Orange stages write 128×88 maps, which cost the most time on the ESP32-S3. Teal stages write 64×44 maps, and blue stages are the 8×6 bottleneck.*

![Curve MAE, strong-edge half-contrast, and Spearman correlation from GoDepthV1 under SSI to the GoDepthV2 family.](paper/final-figures/fig02_collapse_to_recovery.png)

*Curve-holdout progression. Scale-and-shift-invariant training keeps almost none of the teacher's strong horizontal jumps. The anchored loss, then the wider GoDepthV2 network, recovers them.*

![Street, shoreline, and dark-opening photographs with depth maps from GoDepthV1, GoDepthV2S, GoDepthV2M, GoDepthV2, and the teacher.](paper/final-figures/fig03_reference_progression.png)

*Three held-out Megalith-10M scenes. GoDepthV1 flattens foreground silhouettes. GoDepthV2S, GoDepthV2M, and GoDepthV2 recover local separation that approaches the teacher.*

![Horizontal depth profiles through the street crowd and the shoreline figure.](paper/final-figures/fig04_street_profiles_parallax.png)

*Depth along one row of the street crowd and the shoreline figure. On the street row, GoDepthV2 keeps 11.77 px of the teacher's 14.21 px extreme-view separation. On the six-pixel-wide shoreline figure, it overshoots a 0.04 teacher step and produces a 2.17 px jump.*

![Spearman correlation, delta-1 accuracy, and four-dataset mean rank correlation for GoDepthV2, GoDepthV2M, and three lightweight peers.](paper/final-figures/fig05_sensor_benchmark.png)

*Zero-shot scores on NYU Depth v2, iBims-1, Middlebury 2014, and KITTI, using the display center window. Hollow markers are the exported INT8 graphs. The dashed line is a vertical ramp.*

![Beach, dancers, and flowers compared across the teacher, GoDepthV2, GoDepthV2M, FastDepth, and muPyD-Net.](paper/final-figures/fig06a_megalith_peers.png)

*The same three held-out photographs compared with FastDepth and μPyD-Net. GoDepthV2 and GoDepthV2M keep the seated figure, the dancers, and the flower petals. FastDepth breaks up the outdoor scenes, and μPyD-Net collapses to coarse blobs.*

![NYU, iBims-1, Middlebury, and KITTI photographs with sensor ground truth, the teacher, GoDepthV2, FastDepth, PyD-Net, and muPyD-Net.](paper/final-figures/fig06_sensor_qualitative.png)

*The four sensor datasets on the same 176×256 window. Invalid ground-truth pixels are dark gray, and KITTI LiDAR is sparse. GoDepthV2 was not trained on any of these datasets.*

![Log-scale ESP32-S3-CAM buffer sizes compared with the measured 8 MiB PSRAM heap.](paper/final-figures/fig01_memory_budget.png)

*ESP32-S3-CAM buffer sizes. A full RGB still and a 66-view quilt exceed the measured 8.00 MiB PSRAM heap. GoDepthV2's weights and activation arena fit, with 1.22 MiB free after the weave.*

![GoDepthV2 stage time versus MAC share, and ESP32-S3 latency versus curve MAE.](paper/final-figures/fig07_esp32_stage_profile.png)

*On the ESP32-S3, the 128×88 stages take 36% of GoDepthV2's single-core forward time and 18% of its multiply-accumulates. GoDepthV2M's four-group split runs in 367 ms. The GoDepthV2S board time is the 1-epoch graph; the epoch-50 checkpoint has not been timed on the chip.*

![Street, dancers, and dark-opening maps for GoDepthV2M float, host INT8, shift-repair on the ESP32, and the four-group split on the ESP32.](paper/final-figures/fig08_v2m_dwsplit_parity.png)

*GoDepthV2M on the ESP32-S3. Raising one output exponent lets the unsplit graph run, and it distorts the depth maps. Splitting the 768-channel depthwise layer into four magnitude groups restores agreement with the host INT8 map. On the dark opening, the chip copies an error that is already in that host map.*

## Repository Layout

- `src/godepthv2/` — Python library implementing the model architectures, anchored distillation losses, evaluation metrics, disparity shaping, and row-wise weave helpers.
- `tools/` — Command-line entry points for inference, training, ONNX export, INT8 quantization, GoDepthV2M depthwise-split export, sensor evaluation, and TCP frame streaming.
- `weights/` — Released FP32 PyTorch state dicts, static FP32 ONNX graphs, and ESP-DL `w8a8` INT8 binaries for GoDepthV2, GoDepthV2M, and GoDepthV2S.
- `splits/` — Megalith-10M image-ID list (`public.json`, see [`splits/README.md`](splits/README.md)) and split provenance (`public-provenance.json`). Source photographs are not redistributed.
- `camera/` — ESP-IDF project for an ESP32-S3-CAM board (OV5640 capture, ESP-DL INT8 inference, scanline weave, and 4:4:4 JPEG encoding) embedding `weights/godepth-v2.espdl`.
- `GoDepthV2 - Boundary-Preserving Monocular Depth Distillation on a Microcontroller.pdf` — Compiled paper PDF at the repository root.
- `paper/` — LaTeX manuscript sources (`main.tex`), finished figures (`final-figures/`), bibliography (`refs.bib`), and compiled `main.pdf`.
- `measurements/` — Summaries and JSON tables for the paper's experiments and for the supplementary host-to-display streaming measurements.
- `go-realtime-streaming/` — Host CLI and GUI that stream GoDepthV2 holograms to a Looking Glass Go, plus the waiting Go listener and upload/start/stop scripts. See [`go-realtime-streaming/README.md`](go-realtime-streaming/README.md).
- `tests/` — Automated checks covering repository hygiene, weight loading and parity, display packet serialization, and build verification.

## Released Models

| Model | Parameters | Head Size | ESP32-S3 Single-Core | Curve MAE (FP32 / INT8) | 4-Sensor Mean Spearman (FP32 / INT8) | Files |
| --- | ---: | --- | ---: | --- | --- | --- |
| GoDepthV2 | 1.57M | 128 × 88 | 895 ms (811 ms dual-core) | 0.1035 / 0.1161 | 0.791 / 0.754 | `weights/godepth-v2.{pt,onnx,espdl}` |
| GoDepthV2M | 1.19M | 128 × 88 | 367 ms (4-group split) | 0.1091 / 0.1272 | 0.774 / 0.738 | `weights/godepth-v2m.{pt,onnx}`, `weights/godepth-v2m-split.espdl` |
| GoDepthV2S | 568k | 64 × 44 | 161 ms (1-epoch graph) | 0.1160 / — | — / — | `weights/godepth-v2s.pt` |

See `weights/README.md` for training details, checksums, and open validation gates (including the blank-input vertical row-bias gate documented in the paper).

## Training, Export, and Quantization

1. **Train** on a local Megalith-10M image folder and cached Depth Anything V2 Small maps:
   ```bash
   python tools/train.py --arch v2 --name godepth-v2 --images-dir /path/to/megalith/images --cache-dir /path/to/teacher-cache --list train_64k --epochs 50 --loss anchor --grad-weight 0.25 --feat-weight 0.1 --camera-aug
   ```
2. **Export** to static FP32 ONNX (opset 18, batch-norm folded):
   ```bash
   python tools/export_onnx.py --checkpoint weights/godepth-v2.pt --output weights/godepth-v2.onnx
   ```
3. **Quantize** to ESP32-S3 `w8a8` INT8 (requires `esp-ppq`, installed separately):
   ```bash
   python tools/quantize.py --onnx weights/godepth-v2.onnx --output weights/godepth-v2.espdl --images-dir /path/to/megalith/images
   ```
   For GoDepthV2M, `tools/split_v2m_export.py` partitions the 768-channel `s5b` depthwise layer into four magnitude groups before quantization so ESP-DL's per-tensor INT8 scaling matches the host simulator within 0.006 MAE without retraining.

## Building the Paper

`paper/main.pdf` is included. To recompile from source with XeLaTeX and BibTeX:

```bash
cd paper
xelatex main
bibtex main
xelatex main
xelatex main
```

## Camera Firmware

`camera/` is a standard ESP-IDF v5.4+ project targeting `esp32s3`. It embeds `weights/godepth-v2.espdl` directly and fetches `espressif/esp-dl` and `espressif/esp32-camera` via the IDF component manager. To configure optional Wi-Fi delivery, copy `camera/main/wifi_config.h.example` to `camera/main/wifi_config.h` (ignored by Git) and fill in your local network values.

```bash
cd camera
idf.py set-target esp32s3
idf.py build
```

## Measurements and Streaming Supplement

The `measurements/` directory contains summaries and JSON tables for the paper's four core evaluation areas (`distillation.md`, `sensor-benchmarks.md`, `quantization-and-board.md`, `parallax-and-orientation.md`) along with two repository supplements: desktop weave timing (`host-weave.md`) and host-to-display JPEG streaming on a Looking Glass Go (`looking-glass-stream.md`).

## Citation

If you use GoDepthV2, cite the paper and this repository. Machine-readable metadata is in `CITATION.cff`.

```bibtex
@misc{rickert2026godepthv2,
  title  = {GoDepthV2: Boundary-Preserving Monocular Depth Distillation on a Microcontroller},
  author = {Logan Rickert},
  year   = {2026},
  month  = {December},
  url    = {https://github.com/LoganRickert/godepthv2/raw/main/GoDepthV2%20-%20Boundary-Preserving%20Monocular%20Depth%20Distillation%20on%20a%20Microcontroller.pdf}
}
```

## License

Apache License, Version 2.0. See `LICENSE` and `NOTICE.md`.
