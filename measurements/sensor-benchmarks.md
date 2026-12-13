# Sensor Depth Benchmarks and Lightweight Peers

## Protocol

Teacher agreement on Megalith-10M measures distillation fidelity rather than physical metric accuracy. To evaluate geometric ordering against physical range sensors without training on any sensor dataset, GoDepthV2 and GoDepthV2M (both float32 and exported `ESP32_S3_INT8` graphs) were evaluated alongside the teacher, three published lightweight networks, and a zero-parameter vertical ramp baseline across four public benchmarks:

- **NYU Depth v2** (Eigen test split, 654 Kinect scenes)
- **iBims-1 core** (100 indoor laser-scanned scenes, masking holes and transparent glass)
- **Middlebury 2014** (15 quarter-resolution stereo training scenes)
- **KITTI 2015** (200 scene-flow training frames using `disp_occ_0`)

Each model runs at its native resolution (`176 x 256` for GoDepthV2/V2M, `224 x 224` for FastDepth, `512 x 256` for PyD-Net, `48 x 48` for uPyD-Net). Predictions are resampled to the valid sensor mask, inverted if necessary so nearer surfaces are larger, and aligned per image to ground-truth inverse depth `1/z` by closed-form ordinary least squares before computing Spearman rank correlation and `delta1` (fraction of pixels within 1.25x of ground-truth meters). The primary score evaluates the portrait center window matching the target display aspect ratio; full-frame four-set mean Spearman is reported alongside it as a sensitivity check. GoDepthV2S has not been scored on the sensor benchmarks.

## Results (Portrait Center Window)

| Model | NYU rho | NYU delta1 | iBims rho | iBims delta1 | Middlebury rho | Middlebury delta1 | KITTI rho | KITTI delta1 | 4-Set Mean rho | 4-Set Mean delta1 | Full-Frame Mean rho |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 Small (24.8M) | 0.957 | 0.974 | 0.964 | 0.976 | 0.946 | 0.934 | 0.994 | 0.975 | 0.965 | 0.965 | 0.955 |
| GoDepthV2 (FP32, 1.57M) | 0.768 | 0.829 | 0.658 | 0.852 | 0.768 | 0.713 | 0.968 | 0.889 | 0.791 | 0.821 | 0.742 |
| GoDepthV2 (INT8, deployed) | 0.706 | 0.767 | 0.615 | 0.805 | 0.745 | 0.674 | 0.950 | 0.863 | 0.754 | 0.777 | 0.655 |
| GoDepthV2M (FP32, 1.20M) | 0.745 | 0.816 | 0.618 | 0.839 | 0.761 | 0.691 | 0.973 | 0.893 | 0.774 | 0.810 | 0.715 |
| GoDepthV2M (4-Group INT8) | 0.707 | 0.782 | 0.579 | 0.810 | 0.708 | 0.638 | 0.957 | 0.838 | 0.738 | 0.767 | 0.679 |
| FastDepth (1.35M, NYU-trained) | 0.785 | 0.846 | 0.636 | 0.844 | 0.575 | 0.586 | 0.548 | 0.436 | 0.636 | 0.678 | 0.681 |
| PyD-Net (1.97M, KITTI-trained) | 0.461 | 0.633 | 0.295 | 0.659 | 0.445 | 0.452 | 0.851 | 0.690 | 0.513 | 0.609 | 0.487 |
| uPyD-Net (108k) | 0.394 | 0.632 | 0.264 | 0.659 | 0.404 | 0.454 | 0.041 | 0.333 | 0.276 | 0.520 | 0.260 |
| Vertical Ramp (0 params) | 0.592 | 0.685 | 0.348 | 0.674 | 0.562 | 0.514 | 0.962 | 0.821 | 0.616 | 0.674 | 0.552 |

## Interpretation

Domain training explains the individual dataset rankings. FastDepth leads on its NYU Depth v2 training set (0.785 vs. 0.768 Spearman on center crops; 0.843 vs. 0.722 full-frame), and falls below the vertical ramp on Middlebury (0.575) and KITTI (0.548, AbsRel 0.827). PyD-Net exhibits the reverse pattern, reaching 0.851 on KITTI stereo while dropping to 0.295-0.461 indoors. On the KITTI center crop, a monotonic road plane gives the vertical ramp 0.962 Spearman, yet its aligned meter error is 1.423 AbsRel compared with 0.235 for GoDepthV2 FP32 (0.169 INT8) and 0.201 for GoDepthV2M FP32 (0.301 INT8).

Post-training INT8 quantization lowers the equal-weight four-set Spearman mean by 0.037 for GoDepthV2 (0.791 to 0.754) and 0.036 for 4-group-split GoDepthV2M (0.774 to 0.738). Both deployed INT8 graphs remain ahead of all three float32 peer networks in the four-set center-window mean.
