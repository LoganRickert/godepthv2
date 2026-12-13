# Third-Party Notices and Weight Provenance

GoDepthV2 source code and released model weights in `weights/` are licensed under the Apache License, Version 2.0 (see `LICENSE`).

## Teacher Model Attribution

All released GoDepthV2, GoDepthV2M, and GoDepthV2S checkpoints were trained from random initialization using pseudo-labels and intermediate feature targets from **Depth Anything V2 Small**:

- Model: `depth-anything/Depth-Anything-V2-Small-hf`
- Authors: Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao
- License: Apache License, Version 2.0
- Source: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf

The non-commercial Depth Anything V2 Base, Large, and Giant checkpoints (CC-BY-NC-4.0) were not used as teachers for any checkpoint in this repository. No released checkpoint initializes from, fine-tunes, or folds in ImageNet-pretrained weights or any other non-commercial checkpoint.

## Training and Evaluation Datasets

- **Megalith-10M** (`drawthingsai/megalith-10m`): `splits/public.json` stores image identifiers, photographer identifiers, and SHA-256 checksums for the public splits. Photographs are not redistributed in this repository.
- **Sensor benchmarks (evaluation only)**: NYU Depth V2, iBims-1, Middlebury 2014, and KITTI Eigen were used strictly for evaluation and are not redistributed here.

## Embedded Runtime Dependencies

The ESP-IDF camera project in `camera/` depends on Espressif components fetched at build time through `camera/main/idf_component.yml`:

- `espressif/esp-dl` (MIT License)
- `espressif/esp32-camera` (Apache License, Version 2.0)
