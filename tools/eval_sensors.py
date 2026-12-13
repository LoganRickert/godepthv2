"""Evaluate a GoDepthV2 checkpoint against sensor depth on NYU, iBims-1, Middlebury, and KITTI.

Metrics follow the zero-shot affine-invariant protocol: per-image least-squares
scale and shift in inverse depth (1/d), reporting AbsRel, delta1, and Spearman rho
on both center-crop portrait windows and full-frame warped inputs.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from godepthv2.distill import center_box
from godepthv2.geometry import INPUT_H, INPUT_W, resize_rgb
from godepthv2.metrics import predict_pair, spearman
from godepthv2.variants import load_checkpoint


@dataclass
class Sample:
    name: str
    rgb: np.ndarray
    meters: np.ndarray
    valid: np.ndarray


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        kind = handle.readline().strip()
        if kind not in {b"PF", b"Pf"}:
            raise ValueError(f"{path} is not a PFM file")
        width, height = (int(part) for part in handle.readline().split())
        scale = float(handle.readline())
        endian = "<" if scale < 0 else ">"
        count = width * height * (3 if kind == b"PF" else 1)
        values = np.fromfile(handle, dtype=endian + "f", count=count)
    shape = (height, width, 3) if kind == b"PF" else (height, width)
    return np.flipud(values.reshape(shape))


def parse_middlebury_calib(text: str) -> tuple[float, float]:
    focal = re.search(r"cam0=\[([0-9.eE+-]+)", text)
    baseline = re.search(r"baseline=([0-9.eE+-]+)", text)
    if focal is None or baseline is None:
        raise ValueError("Middlebury calib is missing cam0 or baseline")
    fx = float(focal.group(1))
    base = float(baseline.group(1))
    if base > 10:
        base /= 1000.0
    return fx, base


def load_middlebury(data_dir: Path) -> list[Sample]:
    dest = data_dir / "middlebury"
    candidates = [dest / "trainingQ", dest / "MiddEval3" / "trainingQ"]
    root = next((p for p in candidates if p.exists()), None)
    if root is None:
        return []
    samples: list[Sample] = []
    for image_path in sorted(root.glob("*/im0.png")):
        scene = image_path.parent
        disp = read_pfm(scene / "disp0GT.pfm").astype(np.float32)
        fx, baseline = parse_middlebury_calib((scene / "calib.txt").read_text(encoding="utf-8"))
        valid = np.isfinite(disp) & (disp > 0)
        meters = np.zeros_like(disp, dtype=np.float32)
        meters[valid] = np.float32(fx * baseline) / disp[valid]
        rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        samples.append(Sample(scene.name, rgb, meters, valid))
    return samples


def load_ibims(data_dir: Path) -> list[Sample]:
    import scipy.io

    zip_path = data_dir / "ibims" / "ibims1_core_mat.zip"
    if not zip_path.exists():
        return []
    samples: list[Sample] = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in sorted(item for item in archive.namelist() if item.endswith(".mat")):
            data = scipy.io.loadmat(io.BytesIO(archive.read(name)), squeeze_me=True, struct_as_record=False)["data"]
            depth = np.asarray(data.depth, dtype=np.float32)
            measured = np.asarray(data.mask_invalid) != 0
            opaque = np.asarray(data.mask_transp) != 0
            valid = measured & opaque & np.isfinite(depth) & (depth > 1e-4)
            samples.append(Sample(Path(name).stem, np.asarray(data.rgb), depth, valid))
    return samples


def load_nyu(data_dir: Path) -> list[Sample]:
    import h5py
    import scipy.io

    splits_path = data_dir / "nyu" / "splits.mat"
    labeled_path = data_dir / "nyu" / "nyu_depth_v2_labeled.mat"
    if not splits_path.exists() or not labeled_path.exists():
        return []
    test_indexes = scipy.io.loadmat(splits_path)["testNdxs"].astype(np.int64).ravel() - 1
    samples: list[Sample] = []
    with h5py.File(labeled_path, "r") as handle:
        for index in test_indexes:
            image = np.asarray(handle["images"][index]).transpose(2, 1, 0)
            depth = np.asarray(handle["rawDepths"][index], dtype=np.float32).transpose(1, 0)
            valid = np.isfinite(depth) & (depth > 1e-4)
            samples.append(Sample(f"{int(index):04d}", image, depth, valid))
    return samples


def load_kitti(data_dir: Path) -> list[Sample]:
    root = data_dir / "kitti" / "training"
    if not (root / "image_2").exists():
        return []
    samples: list[Sample] = []
    focal, baseline = 721.5377, 0.54
    for image_path in sorted((root / "image_2").glob("*_10.png")):
        raw = cv2.imread(str(root / "disp_occ_0" / image_path.name), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        disp = raw.astype(np.float32) / 256.0
        valid = disp > 0
        meters = np.zeros_like(disp, dtype=np.float32)
        meters[valid] = np.float32(focal * baseline) / disp[valid]
        rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        samples.append(Sample(image_path.stem, rgb, meters, valid))
    return samples


def score_prediction(pred_map: np.ndarray, meters: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    h, w = meters.shape
    lifted = cv2.resize(pred_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    p = lifted[valid].astype(np.float64)
    gt = meters[valid].astype(np.float64)
    gt_inv = 1.0 / gt
    design = np.column_stack([p, np.ones_like(p)])
    scale, shift = np.linalg.lstsq(design, gt_inv, rcond=None)[0]
    if scale < 0:
        scale = 0.0
        shift = float(np.mean(gt_inv))
    pred_inv = np.clip(scale * p + shift, 1e-4, None)
    pred_m = 1.0 / pred_inv
    abs_rel = float(np.mean(np.abs(pred_m - gt) / gt))
    ratio = np.maximum(pred_m / gt, gt / pred_m)
    delta1 = float(np.mean(ratio < 1.25))
    rho = spearman(p, gt_inv)
    return {"abs_rel": abs_rel, "delta1": delta1, "spearman": rho}


def evaluate_dataset(
    model: torch.nn.Module,
    samples: list[Sample],
    device: torch.device,
    geometry: str,
) -> dict[str, float]:
    metrics = {"abs_rel": 0.0, "delta1": 0.0, "spearman": 0.0}
    for sample in samples:
        if geometry == "center":
            x, y, win_w, win_h = center_box(sample.rgb.shape[1], sample.rgb.shape[0])
            rgb_slice = sample.rgb[y : y + win_h, x : x + win_w]
            meters = sample.meters[y : y + win_h, x : x + win_w]
            valid = sample.valid[y : y + win_h, x : x + win_w]
        else:
            rgb_slice = sample.rgb
            meters = sample.meters
            valid = sample.valid
        crop = resize_rgb(rgb_slice, INPUT_W, INPUT_H)
        pred, _head = predict_pair(model, crop, device)
        row = score_prediction(pred, meters, valid)
        for key in metrics:
            metrics[key] += row[key]
    count = max(len(samples), 1)
    return {key: value / count for key, value in metrics.items()} | {"images": len(samples)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot sensor depth evaluation for GoDepthV2.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing nyu/, ibims/, middlebury/, kitti/.")
    parser.add_argument("--datasets", nargs="+", default=["nyu", "ibims", "middlebury", "kitti"])
    parser.add_argument("--geometry", choices=["center", "full", "both"], default="both")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch, _meta = load_checkpoint(args.checkpoint, map_location="cpu")
    model = model.to(device).eval()
    loaders = {
        "nyu": load_nyu,
        "ibims": load_ibims,
        "middlebury": load_middlebury,
        "kitti": load_kitti,
    }
    geometries = ["center", "full"] if args.geometry == "both" else [args.geometry]
    results: dict[str, dict] = {"checkpoint": args.checkpoint.name, "arch": arch, "datasets": {}}

    for name in args.datasets:
        samples = loaders[name](args.data_dir)
        if not samples:
            print(f"{name}: skipped (files not found under {args.data_dir / name})")
            continue
        results["datasets"][name] = {}
        for geom in geometries:
            summary = evaluate_dataset(model, samples, device, geom)
            results["datasets"][name][geom] = summary
            print(
                f"{name:10s} {geom:6s} n={summary['images']:3d} "
                f"abs_rel={summary['abs_rel']:.4f} delta1={summary['delta1']:.4f} rho={summary['spearman']:.4f}"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
