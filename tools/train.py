"""Train or evaluate a GoDepthV2 architecture on the Megalith-10M public split.

All shipped models train from random initialization with Depth Anything V2 Small
(Apache-2.0) as the teacher. Pass --images-dir pointing to the local Megalith-10M
images directory and --cache-dir for cached teacher depth maps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from godepthv2.distill import WindowDataset, cache_teacher, center_box, depth_loss, load_pair, window_pair
from godepthv2.metrics import compare_maps, predict_pair
from godepthv2.model import mac_count, parameter_count
from godepthv2.variants import ARCH_CHOICES, build

ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader_worker(_worker_id: int) -> None:
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def epoch_scale(epoch: int, epochs: int, warmup: int, cosine: bool) -> float:
    if warmup > 0 and epoch <= warmup:
        return epoch / float(warmup)
    if not cosine:
        return 1.0
    span = max(epochs - warmup, 1)
    progress = min(max((epoch - warmup - 1) / span, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def load_split_items(split_path: Path, images_dir: Path, name: str) -> list[dict]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if name not in split:
        raise SystemExit(f"{split_path} has no list named {name!r}")
    items = []
    for item in split[name]:
        copied = dict(item)
        copied["path"] = str((images_dir / item["path"]).resolve())
        items.append(copied)
    return items


def score_items(
    model: torch.nn.Module,
    items: list[dict],
    cache_dir: Path,
    device: torch.device,
    global_scale: bool = True,
) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    rows: list[dict] = []
    keys = ("mae", "spearman", "scale_mae", "edge_mae", "jump_mae", "jump_sign", "row_spearman", "col_spearman")
    totals = {key: 0.0 for key in keys}
    for item in items:
        photo = Path(item["path"])
        rgb, depth = load_pair(photo, cache_dir)
        box = center_box(rgb.shape[1], rgb.shape[0])
        color, target = window_pair(rgb, depth, *box, global_scale=global_scale)
        pred, _head = predict_pair(model, color, device)
        row = compare_maps(pred, target)
        row["key"] = item.get("key", photo.stem)
        rows.append(row)
        for key in keys:
            totals[key] += float(row[key])
    count = max(len(rows), 1)
    summary = {key: totals[key] / count for key in keys}
    summary["photos"] = float(len(rows))
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate GoDepthV2 on Megalith-10M.")
    parser.add_argument("--name", required=True, help="Run name for logs and checkpoint filenames.")
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="v2")
    parser.add_argument("--list", default="train_64k", help="Split list: train_4k, train_16k, train_64k, curve, or report.")
    parser.add_argument("--split", type=Path, default=ROOT / "splits" / "public.json")
    parser.add_argument("--images-dir", type=Path, required=True, help="Path to local Megalith-10M images/ folder.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Directory for cached Depth Anything V2 Small depth maps.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs"), help="Output directory for checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=["anchor", "ssi_edge", "ssi_msgrad", "l1"], default="anchor")
    parser.add_argument("--grad-weight", type=float, default=0.5)
    parser.add_argument("--feat-weight", type=float, default=0.25)
    parser.add_argument("--crop-min", type=float, default=0.4)
    parser.add_argument("--crop-policy", choices=["random", "boundary"], default="random")
    parser.add_argument("--no-vflip", action="store_true")
    parser.add_argument("--camera-aug", action="store_true")
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint or (args.out_dir / f"{args.name}.pt")

    val_name = args.list if args.list in {"curve", "report"} else "curve"
    val_items = load_split_items(args.split, args.images_dir, val_name)
    train_items = load_split_items(args.split, args.images_dir, args.list) if args.list.startswith("train_") else []

    all_photos = [Path(item["path"]) for item in train_items + val_items]
    cache_teacher(all_photos, args.cache_dir, device, depth_only=True)

    if args.eval_only:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build(str(state.get("arch", args.arch))).to(device).eval()
        model.load_state_dict(state["model"])
        summary, rows = score_items(model, val_items, args.cache_dir, device)
        (args.out_dir / f"{args.name}-{val_name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with (args.out_dir / f"{args.name}-{val_name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"eval {val_name}: mae={summary['mae']:.4f} rho={summary['spearman']:.4f} jump_mae={summary['jump_mae']:.4f}")
        return

    seed_everything(args.seed)
    model = build(args.arch).to(device)
    teacher = None
    align = None
    if args.feat_weight > 0.0:
        from godepthv2.teacher_features import FrozenViTFeatures, SkipAlign

        teacher = FrozenViTFeatures().to(device)
        channels = tuple(model.skip_channels[i] for i in model.distill_skips)
        align = SkipAlign(channels).to(device)

    params = list(model.parameters()) + (list(align.parameters()) if align is not None else [])
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)

    print(
        f"train {args.name} arch={args.arch} params={parameter_count(model)} macs={mac_count(model)} "
        f"train={len(train_items)} val={len(val_items)} device={device}",
        flush=True,
    )

    train_photos = [Path(item["path"]) for item in train_items]
    best_mae = float("inf")
    log_path = args.out_dir / f"{args.name}.jsonl"
    log_path.write_text("", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        scale = epoch_scale(epoch, args.epochs, args.warmup_epochs, args.cosine)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        dataset = WindowDataset(
            train_photos,
            args.cache_dir,
            train=True,
            vflip=not args.no_vflip,
            scale_min=args.crop_min,
            global_scale=True,
            crop_policy=args.crop_policy,
            seed=args.seed,
            epoch=epoch,
            camera_aug=args.camera_aug,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=max(args.workers, 0),
            generator=generator,
            pin_memory=device.type == "cuda",
            worker_init_fn=loader_worker if args.workers > 0 else None,
        )
        model.train()
        if align is not None:
            align.train()
        running_loss = 0.0
        batches = 0
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                if align is not None and teacher is not None:
                    pred, skips = model.forward_with_skips(images)
                    loss, _point, _grad = depth_loss(pred, targets, kind=args.loss, grad_weight=args.grad_weight)
                    chosen = [skips[i] for i in model.distill_skips]
                    loss = loss + args.feat_weight * align(chosen, teacher(images))
                else:
                    pred = model(images)
                    loss, _point, _grad = depth_loss(pred, targets, kind=args.loss, grad_weight=args.grad_weight)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu())
            batches += 1

        val, _rows = score_items(model, val_items, args.cache_dir, device)
        record = {"epoch": epoch, "train_loss": running_loss / max(batches, 1), **{f"val_{k}": v for k, v in val.items()}}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={record['train_loss']:.4f} "
            f"val_mae={val['mae']:.4f} val_rho={val['spearman']:.4f} val_jump={val['jump_mae']:.4f}",
            flush=True,
        )
        payload = {
            "arch": args.arch,
            "epoch": epoch,
            "params": parameter_count(model),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, checkpoint)
        if val["mae"] < best_mae:
            best_mae = val["mae"]
            torch.save(payload, checkpoint.with_name(f"{checkpoint.stem}-best.pt"))


if __name__ == "__main__":
    main()
