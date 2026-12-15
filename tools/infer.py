"""Run GoDepthV2 depth inference on an image or folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from godepthv2.distill import center_box
from godepthv2.geometry import INPUT_H, INPUT_W, cover_rgb, resize_rgb
from godepthv2.preview import colorize, predict_depth, write_rgb
from godepthv2.variants import load_checkpoint

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def network_rgb(rgb: np.ndarray, resize: bool) -> np.ndarray:
    """Return the 176×256 network image.

    ``resize`` scales the photo until it covers that window, then center-crops.
    Otherwise the largest 176:256 window is taken from the original pixels and
    resized.
    """

    if resize:
        return cover_rgb(rgb, INPUT_W, INPUT_H)
    x, y, win_w, win_h = center_box(rgb.shape[1], rgb.shape[0])
    return resize_rgb(rgb[y : y + win_h, x : x + win_w], INPUT_W, INPUT_H)


def infer_image(
    model: torch.nn.Module,
    image_path: Path,
    out_dir: Path,
    device: torch.device,
    save_npy: bool,
    resize: bool,
) -> None:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crop = network_rgb(rgb, resize)
    nearer = predict_depth(model, crop, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    write_rgb(out_dir / f"{stem}_depth.png", colorize(nearer))
    if save_npy:
        np.save(out_dir / f"{stem}_depth.npy", nearer.astype(np.float32))
    print(f"{image_path.name}: shape={nearer.shape} min={nearer.min():.4f} max={nearer.max():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GoDepthV2 depth inference on an image or folder.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a .pt release checkpoint.")
    parser.add_argument("--input", type=Path, required=True, help="Input image or folder of images.")
    parser.add_argument("--output", type=Path, default=Path("out"), help="Output directory.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-npy", action="store_true", help="Also save float32 .npy depth maps.")
    parser.add_argument(
        "--resize",
        action="store_true",
        help="Scale any photo so it covers 176x256, then center-crop. Wide photos lose the sides. Tall photos lose the top and bottom.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    model, arch, _meta = load_checkpoint(args.checkpoint, map_location="cpu")
    model = model.to(device).eval()
    print(f"loaded {args.checkpoint.name} arch={arch} device={device}")

    paths = [args.input] if args.input.is_file() else sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"no images found at {args.input}")
    for path in paths:
        infer_image(model, path, args.output, device, args.save_npy, args.resize)


if __name__ == "__main__":
    main()
