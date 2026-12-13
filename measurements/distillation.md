# Distillation Progression and Generalization

## Mechanism

When a compact depth student is trained with a scale-and-shift-invariant (SSI) loss, each predicted depth map is normalized by its own spread before comparing it to the teacher map. Because a smooth vertical ramp captures the typical sky-to-ground gradient across outdoor scenes, normalizing away scale allows the student to obtain moderate global rank correlation while flattening local depth jumps around small foreground subjects. In view synthesis, horizontal pixel shift between extreme views is directly proportional to the depth step across a foreground outline, so flattened jumps leave foreground objects nearly static against the background.

Removing variance division via an anchored objective fixes this collapse. The anchored loss sums unit-scale L1 error, a signed multi-stride depth-jump penalty on pixel pairs separated by 2, 4, or 8 pixels where the teacher depth changes by at least 0.15, and a multi-scale gradient term (`L1 + 0.75 * L_jump + 0.25 * L_grad`). For the 50-epoch 64k runs, an additional feature-alignment term (`0.1 * L_feat`) matches intermediate student skips (`s3`, `s4`) to frozen Depth Anything V2 Small ViT-S/14 tokens during training only.

## Curve Holdout Progression

All models were trained from random initialization on photographer-disjoint Megalith-10M subsets (`splits/public.json`, capped at 10 photos per photographer) using Depth Anything V2 Small as the teacher, and evaluated on the 1,000-photograph curve holdout. *Half-contrast retention* measures the fraction of strong horizontal teacher jumps (`|delta d| >= 0.15` across 4 pixels) where the student predicts the correct sign and at least half of the teacher step, averaged over the 94 curve scenes containing at least 32 qualifying pairs.

| Model | Loss | Train Images | MAE | Near MAE | Spearman | Inversions | Frozen Half-Contrast | Boundary F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GoDepthV1 (170k, ep. 30) | SSI | 4,000 | 0.187 | 0.360 | 0.717 | 29 | 0.03% | 0.546 |
| GoDepthV1 + Edge (170k) | SSI + edge | 4,000 | 0.174 | 0.191 | 0.716 | 31 | 7.2% | 0.573 |
| GoDepthV1 + Anchor (170k) | Anchored | 4,000 | 0.160 | 0.247 | 0.731 | 22 | 23.9% | 0.625 |
| GoDepthV1 + Anchor (170k) | Anchored | 64,000 | 0.118 | 0.174 | 0.825 | 12 | 54.5% | 0.723 |
| GoDepthV2 depth-only (1.57M) | Anchored | 64,000 | 0.105 | 0.151 | 0.859 | 10 | 62.1% | 0.755 |
| GoDepthV2 (1.57M, ep. 43) | Anchored + feat | 64,000 | 0.1035 | 0.151 | 0.867 | 9 | 61.0% | 0.756 |
| GoDepthV2M (1.20M, ep. 50) | Anchored + feat | 64,000 | 0.1091 | 0.161 | 0.855 | 5 | 55.6% | 0.736 |
| GoDepthV2S (568k, ep. 50) | Anchored + feat | 64,000 | 0.1158 | 0.167 | 0.831 | 10 | 43.6% | 0.702 |

Two ImageNet-pretrained encoder comparisons trained under 4k SSI (evaluation only, never exported) scored 0.152 MAE / 0.806 Spearman (MobileNetV3-Small + decoder) and 0.158 MAE / 0.805 Spearman (MobileNetV2 + decoder). All three from-scratch GoDepthV2 students outperform both ImageNet-started runs on the curve holdout.

On the 170k GoDepthV1 architecture at 4k images, adding the signed edge jump penalty while retaining SSI raised frozen half-contrast retention from 0.03% to 7.2%, and quadrupling the gradient weight under SSI+edge dropped retention back to 0.64% (seed 0) and 0.20% (seed 2). Dropping SSI variance division with the anchored loss on the same 170k model jumped retention to 23.9% at 4k images and 54.5% at 64k images.

## Sealed Report Holdout

GoDepthV2 (epoch 43) was scored once in float32 and once in post-training `w8a8` INT8 on the sealed 1,000-photograph report holdout (265 unseen photographers). GoDepthV2M and GoDepthV2S were not evaluated on the sealed report split.

| Split | Precision | MAE | Near MAE | Spearman | Inversions | 95% Bootstrap CI (MAE) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Curve (259 photographers) | FP32 | 0.1035 | 0.151 | 0.867 | 9 | 0.099 - 0.110 |
| Curve (259 photographers) | INT8 | 0.1161 | 0.168 | 0.841 | 9 | --- |
| Report (265 photographers) | FP32 | 0.1067 | 0.163 | 0.855 | 11 | 0.102 - 0.115 |
| Report (265 photographers) | INT8 | 0.1189 | 0.180 | 0.830 | 11 | 0.115 - 0.129 |

The curve-to-report difference is 0.0032 MAE in float32 and 0.0028 MAE in INT8. Post-training `w8a8` quantization adds 0.0126 MAE on curve and 0.0122 MAE on report, with 0.990 FP32-vs-INT8 cosine similarity.
