"""Teacher caching, window datasets, and anchored distillation losses."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from godepthv2.geometry import (
    INPUT_H,
    INPUT_W,
    cache_size,
    resize_depth,
    resize_rgb,
    scale_to_unit,
    train_window,
    window_at_scale,
    window_origin,
    window_shape,
)
from godepthv2.preview import upsample_depth

TEACHER_ID = "depth-anything/Depth-Anything-V2-Small-hf"
GRAD_WEIGHT = 0.5
JUMP_GAP = 4
JUMP_THRESHOLD = 0.15
EDGE_GAPS = (2, 4, 8)
EDGE_THRESHOLD = 0.15
EDGE_WEIGHT = 1.0
ENVELOPE_QUANTILE = 0.15
ENVELOPE_TAU = 0.04
ENVELOPE_SIGMA = 8.0
ENVELOPE_FMIN = 0.005
ENVELOPE_FMAX = 0.75
ENVELOPE_JUMP = 0.04


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cache_file(photo: Path, cache_dir: Path) -> Path:
    digest = hashlib.sha1(str(photo.resolve()).lower().encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.npz"


def frame_cache_file(photo: Path, cache_dir: Path) -> Path:
    return cache_dir.parent / "frame-cache" / f"{cache_file(photo, cache_dir).stem}.npy"


def cache_ready(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def load_pair(photo: Path, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load resized RGB and cached teacher depth on a matching grid."""

    from godepthv2.packed_cache import load_packed

    packed = load_packed(cache_file(photo, cache_dir).stem)
    if packed is not None:
        return packed
    with np.load(cache_file(photo, cache_dir)) as archive:
        depth = archive["depth"].astype(np.float32)
        if "rgb" in archive.files:
            return archive["rgb"], depth
        width = int(archive["cache_w"]) if "cache_w" in archive.files else depth.shape[1]
        height = int(archive["cache_h"]) if "cache_h" in archive.files else depth.shape[0]
    frame_path = frame_cache_file(photo, cache_dir)
    if frame_path.exists():
        return np.load(frame_path), depth
    rgb = load_rgb(photo)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = resize_rgb(rgb, width, height)
    return rgb, depth


def cache_teacher(photos: list[Path], cache_dir: Path, device: torch.device, depth_only: bool = False) -> None:
    from godepthv2.packed_cache import _load_index, pack_ready

    if pack_ready():
        index = _load_index()
        missing = [photo for photo in photos if cache_file(photo, cache_dir).stem not in index]
        if not missing:
            print(f"packed cache ready ({len(photos)} maps)")
            return
    pending = [photo for photo in photos if not cache_ready(cache_file(photo, cache_dir))]
    if not pending:
        print(f"teacher cache ready ({len(photos)} maps)")
        return
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    cache_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained(TEACHER_ID)
    model = AutoModelForDepthEstimation.from_pretrained(TEACHER_ID).to(device).eval()
    for index, photo in enumerate(pending, start=1):
        rgb = load_rgb(photo)
        src_h, src_w = rgb.shape[:2]
        dst_w, dst_h = cache_size(src_w, src_h)
        small = rgb if (dst_w, dst_h) == (src_w, src_h) else resize_rgb(rgb, dst_w, dst_h)
        inputs = processor(images=Image.fromarray(small), return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            predicted = model(**inputs).predicted_depth
        predicted = F.interpolate(
            predicted.unsqueeze(1),
            size=small.shape[:2],
            mode="bicubic",
            align_corners=False,
        )
        depth = predicted[0, 0].detach().float().cpu().numpy().astype(np.float16)
        payload = {
            "depth": depth,
            "cache_w": np.int32(dst_w),
            "cache_h": np.int32(dst_h),
        }
        if not depth_only:
            payload["rgb"] = np.ascontiguousarray(small)
        np.savez(cache_file(photo, cache_dir), **payload)
        frame_path = frame_cache_file(photo, cache_dir)
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(frame_path, np.ascontiguousarray(small))
        if index == 1 or index == len(pending) or index % 25 == 0:
            print(f"cached {index}/{len(pending)} {photo.name}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def window_pair(
    rgb: np.ndarray,
    depth: np.ndarray,
    x: int,
    y: int,
    win_w: int,
    win_h: int,
    global_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop and resize RGB and depth to the 176x256 portrait window."""

    source = scale_to_unit(depth) if global_scale else depth
    color = resize_rgb(rgb[y : y + win_h, x : x + win_w], INPUT_W, INPUT_H)
    sliced = resize_depth(source[y : y + win_h, x : x + win_w], INPUT_W, INPUT_H)
    if global_scale:
        return color, np.clip(sliced, 0.0, 1.0).astype(np.float32)
    return color, scale_to_unit(sliced)


def center_box(width: int, height: int) -> tuple[int, int, int, int]:
    win_w, win_h = window_shape(width, height)
    x, y = window_origin(width, height, win_w, win_h)
    return x, y, win_w, win_h


def qualifying_jump_count(depth: np.ndarray, gap: int = JUMP_GAP, threshold: float = JUMP_THRESHOLD) -> int:
    horizontal = int(np.count_nonzero(np.abs(depth[:, gap:] - depth[:, :-gap]) >= threshold))
    vertical = int(np.count_nonzero(np.abs(depth[gap:, :] - depth[:-gap, :]) >= threshold))
    return horizontal + vertical


def choose_boundary_window(
    rgb: np.ndarray,
    depth: np.ndarray,
    scale_min: float,
    rng: np.random.Generator,
    global_scale: bool = True,
    alternatives: int = 7,
) -> tuple[tuple[int, int, int, int], dict]:
    height, width = rgb.shape[:2]
    scale = float(rng.uniform(scale_min, 1.0))
    boxes = [window_at_scale(width, height, scale, rng) for _ in range(1 + alternatives)]
    scores = []
    for box in boxes:
        _color, target = window_pair(rgb, depth, *box, global_scale=global_scale)
        scores.append(qualifying_jump_count(target))
    chosen = int(np.argmax(scores))
    return boxes[chosen], {"scale": scale, "selected_pairs": int(scores[chosen])}


def context_arrays(rgb: np.ndarray, x: int, y: int, win_w: int, win_h: int) -> tuple[np.ndarray, np.ndarray]:
    thumb = resize_rgb(rgb, 64, 64)
    height, width = rgb.shape[:2]
    loc = np.array(
        [x / max(width, 1), y / max(height, 1), win_w / max(width, 1), win_h / max(height, 1)],
        dtype=np.float32,
    )
    return thumb, loc


class WindowDataset(Dataset):
    def __init__(
        self,
        photos: list[Path],
        cache_dir: Path,
        train: bool,
        vflip: bool = True,
        scale_min: float = 0.4,
        global_scale: bool = False,
        contextual: bool = False,
        crop_policy: str = "random",
        seed: int = 0,
        epoch: int = 1,
        roll_y: bool = False,
        camera_aug: bool = False,
    ) -> None:
        self.photos = photos
        self.cache_dir = cache_dir
        self.train = train
        self.vflip = vflip
        self.scale_min = scale_min
        self.global_scale = global_scale
        self.contextual = contextual
        self.crop_policy = crop_policy
        self.seed = seed
        self.epoch = epoch
        self.roll_y = roll_y
        self.camera_aug = camera_aug

    def __len__(self) -> int:
        return len(self.photos)

    def __getitem__(self, index: int):
        photo = self.photos[index]
        rgb, depth = load_pair(photo, self.cache_dir)
        height, width = rgb.shape[:2]
        if self.train and self.crop_policy == "boundary":
            rng = np.random.default_rng([self.seed, self.epoch, index])
            (x, y, win_w, win_h), _info = choose_boundary_window(
                rgb, depth, self.scale_min, rng, global_scale=self.global_scale
            )
        elif self.train:
            x, y, win_w, win_h = train_window(width, height, self.scale_min)
        else:
            x, y, win_w, win_h = center_box(width, height)
        color, target = window_pair(rgb, depth, x, y, win_w, win_h, global_scale=self.global_scale)
        thumb = loc = None
        if self.contextual:
            thumb, loc = context_arrays(rgb, x, y, win_w, win_h)
        if self.train and random.random() < 0.5:
            color = np.ascontiguousarray(color[:, ::-1])
            target = np.ascontiguousarray(target[:, ::-1])
            if thumb is not None:
                thumb = np.ascontiguousarray(thumb[:, ::-1])
                loc = loc.copy()
                loc[0] = 1.0 - loc[0] - loc[2]
        if self.train and self.vflip and random.random() < 0.5:
            color = np.ascontiguousarray(color[::-1, :])
            target = np.ascontiguousarray(target[::-1, :])
            if thumb is not None:
                thumb = np.ascontiguousarray(thumb[::-1, :])
                loc = loc.copy()
                loc[1] = 1.0 - loc[1] - loc[3]
        if self.train and self.roll_y:
            shift = random.randrange(color.shape[0])
            if shift:
                color = np.ascontiguousarray(np.roll(color, shift, axis=0))
                target = np.ascontiguousarray(np.roll(target, shift, axis=0))
        if self.train and self.camera_aug:
            height, width = color.shape[:2]
            angle = random.uniform(-8.0, 8.0)
            matrix = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), angle, 1.0)
            matrix[0, 2] += random.uniform(-0.04, 0.04) * width
            matrix[1, 2] += random.uniform(-0.04, 0.04) * height
            color = cv2.warpAffine(
                color, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            target = cv2.warpAffine(
                target, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
        if self.train and random.random() < 0.8:
            if self.camera_aug:
                scale = np.random.uniform(0.8, 1.2, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.08, size=(1, 1, 3)).astype(np.float32)
            else:
                scale = np.random.uniform(0.9, 1.1, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
            color = np.clip(color.astype(np.float32) * scale + bias * 255.0, 0, 255).astype(np.uint8)
        if self.train and self.camera_aug and random.random() < 0.3:
            color = cv2.GaussianBlur(color, (3, 3), 0)
        if self.train and self.camera_aug and random.random() < 0.3:
            quality = random.randint(40, 90)
            ok, encoded = cv2.imencode(
                ".jpg", cv2.cvtColor(color, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            )
            if ok:
                decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape[:2] == color.shape[:2]:
                    color = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(np.ascontiguousarray(color)).permute(2, 0, 1).float() / 255.0
        label = torch.from_numpy(np.ascontiguousarray(target)).unsqueeze(0).float()
        if not self.contextual:
            return image, label
        thumb_t = torch.from_numpy(np.ascontiguousarray(thumb)).permute(2, 0, 1).float() / 255.0
        loc_t = torch.from_numpy(np.ascontiguousarray(loc)).float()
        return (image, thumb_t, loc_t), label


def order_loss(pred: torch.Tensor, target: torch.Tensor, pairs: int = 256) -> torch.Tensor:
    flat_pred = pred.reshape(pred.shape[0], -1)
    flat_target = target.reshape(target.shape[0], -1)
    count = flat_pred.shape[1]
    left = torch.randint(0, count, (pred.shape[0], pairs), device=pred.device)
    right = torch.randint(0, count, (pred.shape[0], pairs), device=pred.device)
    target_delta = flat_target.gather(1, left) - flat_target.gather(1, right)
    pred_delta = flat_pred.gather(1, left) - flat_pred.gather(1, right)
    return torch.relu(-target_delta.sign() * pred_delta).mean()


def _ssi_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    flat_pred = pred.flatten(2)
    flat_target = target.flatten(2)
    pred_med = flat_pred.median(dim=2).values.view(-1, 1, 1, 1)
    target_med = flat_target.median(dim=2).values.view(-1, 1, 1, 1)
    pred_mad = (pred - pred_med).abs().mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    target_mad = (target - target_med).abs().mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return ((pred - pred_med) / pred_mad - (target - target_med) / target_mad).abs()


def _ssi(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _ssi_map(pred, target).mean()


def _remove_row_mean(value: torch.Tensor) -> torch.Tensor:
    return value - value.mean(dim=3, keepdim=True)


def _multi_scale_grad(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    total = pred.new_zeros(())
    scales = 0
    for scale in (1, 2, 4, 8):
        if min(pred.shape[-2:]) // scale < 2:
            break
        left = pred if scale == 1 else F.avg_pool2d(pred, scale)
        right = target if scale == 1 else F.avg_pool2d(target, scale)
        dx = (left[:, :, :, 1:] - left[:, :, :, :-1] - (right[:, :, :, 1:] - right[:, :, :, :-1])).abs().mean()
        dy = (left[:, :, 1:, :] - left[:, :, :-1, :] - (right[:, :, 1:, :] - right[:, :, :-1, :])).abs().mean()
        total = total + dx + dy
        scales += 1
    return total / scales


def _gaussian_kernel(radius: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    return (kernel / kernel.sum()).view(1, 1, -1)


def far_envelope_torch(
    target: torch.Tensor,
    quantile: float = ENVELOPE_QUANTILE,
    sigma: float = ENVELOPE_SIGMA,
) -> torch.Tensor:
    tails = torch.quantile(target.detach(), quantile, dim=-1)
    radius = max(1, int(round(3.0 * sigma)))
    kernel = _gaussian_kernel(radius, sigma, tails.device, tails.dtype)
    smoothed = F.conv1d(F.pad(tails, (radius, radius), mode="reflect"), kernel)
    return smoothed.unsqueeze(-1)


def envelope_mask_torch(
    target: torch.Tensor,
    quantile: float = ENVELOPE_QUANTILE,
    tau: float = ENVELOPE_TAU,
    sigma: float = ENVELOPE_SIGMA,
) -> torch.Tensor:
    background = far_envelope_torch(target, quantile, sigma)
    return (target.detach() - background) >= tau


def _balanced_mean(error: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flat_error = error.flatten(1)
    flat_mask = mask.flatten(1)
    count = flat_error.shape[1]
    foreground_count = flat_mask.sum(dim=1)
    fraction = foreground_count.to(error.dtype) / count
    valid = (fraction >= ENVELOPE_FMIN) & (fraction <= ENVELOPE_FMAX)
    foreground = (flat_error * flat_mask).sum(dim=1) / foreground_count.clamp_min(1).to(error.dtype)
    background_count = (count - foreground_count).clamp_min(1).to(error.dtype)
    background = (flat_error * ~flat_mask).sum(dim=1) / background_count
    balanced = 0.5 * (foreground + background)
    ordinary = flat_error.mean(dim=1)
    return torch.where(valid, balanced, ordinary).mean()


def crossing_jump_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    gaps: tuple[int, ...] = EDGE_GAPS,
    threshold: float = ENVELOPE_JUMP,
) -> torch.Tensor:
    per_sum = pred.new_zeros(pred.shape[0])
    per_count = pred.new_zeros(pred.shape[0])
    for gap in gaps:
        for axis in (2, 3):
            if axis == 2:
                teacher_jump = target[:, :, gap:, :] - target[:, :, :-gap, :]
                student_jump = pred[:, :, gap:, :] - pred[:, :, :-gap, :]
                crossed = mask[:, :, gap:, :] != mask[:, :, :-gap, :]
            else:
                teacher_jump = target[:, :, :, gap:] - target[:, :, :, :-gap]
                student_jump = pred[:, :, :, gap:] - pred[:, :, :, :-gap]
                crossed = mask[:, :, :, gap:] != mask[:, :, :, :-gap]
            keep = crossed & (teacher_jump.abs() >= threshold)
            error = (student_jump - teacher_jump).abs()
            per_sum = per_sum + (error * keep).flatten(1).sum(dim=1)
            per_count = per_count + keep.flatten(1).sum(dim=1).to(per_sum.dtype)
    valid = per_count > 0
    if not bool(valid.any()):
        return pred.new_zeros(())
    return (per_sum[valid] / per_count[valid]).mean()


def edge_jump_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    gaps: tuple[int, ...] = EDGE_GAPS,
    threshold: float = EDGE_THRESHOLD,
) -> torch.Tensor:
    """Match signed depth jumps across strong teacher discontinuities."""

    per_sum = pred.new_zeros(pred.shape[0])
    per_count = pred.new_zeros(pred.shape[0])
    for gap in gaps:
        for axis in (2, 3):
            if axis == 2:
                teacher_jump = target[:, :, gap:, :] - target[:, :, :-gap, :]
                student_jump = pred[:, :, gap:, :] - pred[:, :, :-gap, :]
            else:
                teacher_jump = target[:, :, :, gap:] - target[:, :, :, :-gap]
                student_jump = pred[:, :, :, gap:] - pred[:, :, :, :-gap]
            mask = teacher_jump.abs() >= threshold
            error = (student_jump - teacher_jump).abs()
            per_sum = per_sum + (error * mask).flatten(1).sum(dim=1)
            per_count = per_count + mask.flatten(1).sum(dim=1).to(per_sum.dtype)
    valid = per_count > 0
    if not bool(valid.any()):
        return pred.new_zeros(())
    return (per_sum[valid] / per_count[valid]).mean()


def residual_target_loss(curve: torch.Tensor, residual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    curve_map = curve if curve.shape[-2:] == target.shape[-2:] else upsample_depth(curve)
    residual_map = residual if residual.shape[-2:] == target.shape[-2:] else upsample_depth(residual)
    background = far_envelope_torch(target)
    excess = (target - background).clamp_min(0)
    return (curve_map - background).abs().mean() + (residual_map - excess).abs().mean()


def depth_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    rank_weight: float = 0.0,
    kind: str = "anchor",
    grad_weight: float = GRAD_WEIGHT,
    curve: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute anchored, SSI, or L1 distillation loss over upsampled student maps."""

    lifted = pred if pred.shape[-2:] == target.shape[-2:] else upsample_depth(pred)
    point = (lifted - target).abs().mean()
    if kind == "anchor":
        grad = _multi_scale_grad(lifted, target)
        loss = point + 0.75 * edge_jump_loss(lifted, target) + grad_weight * grad
        return loss, point, grad
    if kind == "ssi_derow":
        pred_rows = _remove_row_mean(lifted)
        target_rows = _remove_row_mean(target)
        grad = _multi_scale_grad(pred_rows, target_rows)
        loss = _ssi(pred_rows, target_rows) + grad_weight * grad + 0.1 * (pred_rows - target_rows).abs().mean()
        return loss, point, grad
    if kind in {"ssi_msgrad", "ssi_edge", "ssi_envelope"}:
        grad = _multi_scale_grad(lifted, target)
        if kind == "ssi_envelope":
            mask = envelope_mask_torch(target)
            loss = (
                _balanced_mean(_ssi_map(lifted, target), mask)
                + grad_weight * grad
                + 0.1 * _balanced_mean((lifted - target).abs(), mask)
                + EDGE_WEIGHT * crossing_jump_loss(lifted, target, mask)
            )
            if curve is not None and residual is not None:
                loss = loss + residual_target_loss(curve, residual, target)
            return loss, point, grad
        loss = _ssi(lifted, target) + grad_weight * grad + 0.1 * point
        if kind == "ssi_edge":
            loss = loss + EDGE_WEIGHT * edge_jump_loss(lifted, target)
        return loss, point, grad
    dx = (lifted[:, :, :, 1:] - lifted[:, :, :, :-1] - (target[:, :, :, 1:] - target[:, :, :, :-1])).abs().mean()
    dy = (lifted[:, :, 1:, :] - lifted[:, :, :-1, :] - (target[:, :, 1:, :] - target[:, :, :-1, :])).abs().mean()
    grad = dx + dy
    loss = point + GRAD_WEIGHT * grad
    if rank_weight:
        loss = loss + rank_weight * order_loss(lifted, target)
    return loss, point, grad
