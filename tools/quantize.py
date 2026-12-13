"""Quantize a GoDepthV2 ONNX file to ESP-DL INT8 (.espdl) via ESP-PPQ.

Calibration uses 32 stratified center windows from the Megalith-10M training split.
ESP-PPQ is an optional external dependency and is not required to run inference
with the shipped .espdl files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from godepthv2.distill import center_box
from godepthv2.geometry import INPUT_H, INPUT_W, resize_rgb

ROOT = Path(__file__).resolve().parent.parent


def window_rgb(photo: Path) -> np.ndarray:
    bgr = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(photo)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, y, win_w, win_h = center_box(rgb.shape[1], rgb.shape[0])
    return resize_rgb(rgb[y : y + win_h, x : x + win_w], INPUT_W, INPUT_H)


def as_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0


def stratified(photos: list[Path], count: int = 32) -> list[Path]:
    buckets: dict[str, list[Path]] = {}
    for photo in photos:
        buckets.setdefault(photo.parent.name, []).append(photo)
    chosen: list[Path] = []
    while len(chosen) < count and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop(len(buckets[key]) // 2))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize a GoDepthV2 ONNX model to .espdl for ESP32-S3.")
    parser.add_argument("--onnx", type=Path, required=True, help="Input FP32 ONNX graph.")
    parser.add_argument("--output", type=Path, required=True, help="Output .espdl file.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Path to local Megalith-10M images/ folder.")
    parser.add_argument("--split", type=Path, default=ROOT / "splits" / "public.json")
    parser.add_argument("--quant-type", default="w8a8", choices=["w8a8", "w8a16", "w16a16"])
    parser.add_argument("--calib-count", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    try:
        from esp_ppq.api import espdl_quantize_onnx
    except ImportError as exc:
        raise SystemExit("esp_ppq is required for quantization; install ESP-PPQ in a separate environment.") from exc

    split = json.loads(args.split.read_text(encoding="utf-8"))
    train_key = str(split.get("selected_train", "train_64k"))
    train_photos = [args.images_dir / item["path"] for item in split[train_key]]
    calib_photos = stratified(train_photos, count=args.calib_count)
    windows = torch.stack([as_tensor(window_rgb(p)) for p in calib_photos])
    probe = as_tensor(window_rgb(args.images_dir / split["curve"][0]["path"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    espdl_quantize_onnx(
        onnx_import_file=str(args.onnx),
        espdl_export_file=str(args.output),
        calib_dataloader=DataLoader(TensorDataset(windows), batch_size=1, shuffle=False),
        calib_steps=windows.shape[0],
        input_shape=[1, 3, INPUT_H, INPUT_W],
        inputs=[probe.unsqueeze(0)],
        target="esp32s3",
        quant_type=args.quant_type,
        collate_fn=lambda batch: batch[0].to(args.device),
        device=args.device,
        error_report=True,
        export_test_values=True,
        verbose=1,
    )
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
