"""Teacher-relative depth evaluation metrics."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from godepthv2.geometry import HEAD_H, HEAD_W, INPUT_H, INPUT_W
from godepthv2.preview import shape_disparity


def ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) * 0.5)[inverse]


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    correlation = np.corrcoef(ranks(left), ranks(right))[0, 1]
    if not np.isfinite(correlation):
        return float("nan")
    return float(correlation)


def raw_head(model: torch.nn.Module, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    array = rgb.astype(np.float32)
    if array.max() > 1.5:
        array = array / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor)
    return pred[0, 0].detach().float().cpu().numpy()


def round_trip(teacher: np.ndarray) -> np.ndarray:
    """Area-downsample to the 88x128 head grid, then bilinear-lift back to 176x256."""

    small = cv2.resize(teacher, (HEAD_W, HEAD_H), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)


def grid_ratio(depth: np.ndarray, period: int = 8) -> float:
    """Mean absolute step on every period-th boundary divided by non-boundary steps."""

    ratios = []
    for axis in (0, 1):
        steps = np.abs(np.diff(depth, axis=axis))
        if steps.size == 0:
            continue
        boundary = (np.arange(steps.shape[axis]) + 1) % period == 0
        if axis == 1:
            on = steps[:, boundary]
            off = steps[:, ~boundary]
        else:
            on = steps[boundary, :]
            off = steps[~boundary, :]
        off_mean = float(off.mean()) if off.size else 0.0
        if off_mean > 1e-8:
            ratios.append(float(on.mean()) / off_mean)
    if not ratios:
        return float("nan")
    return float(np.mean(ratios))


def boundary_f1(student: np.ndarray, teacher: np.ndarray, tolerance: int = 2) -> float:
    """F1 between top-decile depth gradients within a pixel tolerance."""

    def edges(depth: np.ndarray) -> np.ndarray:
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        magnitude = gx + gy
        return magnitude >= np.percentile(magnitude, 90)

    teacher_edge = edges(teacher)
    student_edge = edges(student)
    kernel = np.ones((tolerance * 2 + 1, tolerance * 2 + 1), np.uint8)
    teacher_near = cv2.dilate(teacher_edge.astype(np.uint8), kernel).astype(bool)
    student_near = cv2.dilate(student_edge.astype(np.uint8), kernel).astype(bool)
    true_positive = np.logical_and(student_edge, teacher_near).sum()
    false_positive = student_edge.sum() - true_positive
    false_negative = teacher_edge.sum() - np.logical_and(teacher_edge, student_near).sum()
    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    return float(2 * precision * recall / (precision + recall + 1e-8))


def view_shift_error(student: np.ndarray, teacher: np.ndarray) -> float:
    """Mean absolute extreme-view displacement error in window pixels."""

    return float(np.mean(np.abs(shape_disparity(student) - shape_disparity(teacher))))


def signed_contrast(
    student: np.ndarray,
    teacher: np.ndarray,
    gap: int = 4,
    threshold: float = 0.15,
) -> dict[str, float]:
    """Evaluate strong horizontal depth jumps against teacher sign and magnitude.

    `contrast_direction` is the fraction of qualifying pairs with matching sign.
    `contrast_half` is the fraction that also retain at least half the teacher jump.
    """

    teacher_jump = teacher[:, gap:] - teacher[:, :-gap]
    student_jump = student[:, gap:] - student[:, :-gap]
    mask = np.abs(teacher_jump) >= threshold
    count = int(mask.sum())
    if count == 0:
        return {
            "contrast_pairs": 0.0,
            "contrast_direction": float("nan"),
            "contrast_half": float("nan"),
            "contrast_backwards": float("nan"),
        }
    signed = student_jump[mask] * np.sign(teacher_jump[mask])
    return {
        "contrast_pairs": float(count),
        "contrast_direction": float(np.mean(signed > 0)),
        "contrast_half": float(np.mean(signed >= 0.5 * np.abs(teacher_jump[mask]))),
        "contrast_backwards": float(np.mean(signed <= -0.5 * np.abs(teacher_jump[mask]))),
    }


def false_edge_rate(
    student: np.ndarray,
    teacher: np.ndarray,
    gap: int = 4,
    teacher_flat: float = 0.05,
    student_edge: float = 0.15,
) -> float:
    """Fraction of teacher-flat horizontal pairs where the student invents a strong jump."""

    teacher_jump = np.abs(teacher[:, gap:] - teacher[:, :-gap])
    student_jump = np.abs(student[:, gap:] - student[:, :-gap])
    flat = teacher_jump < teacher_flat
    if not np.any(flat):
        return float("nan")
    return float(np.mean(student_jump[flat] >= student_edge))


def compare_maps(
    student: np.ndarray,
    teacher: np.ndarray,
    head: np.ndarray | None = None,
) -> dict[str, float]:
    constant = np.full_like(teacher, 0.5)
    teacher_head = cv2.resize(teacher, (HEAD_W, HEAD_H), interpolation=cv2.INTER_AREA)
    error = np.abs(student - teacher)
    near = teacher >= 0.75
    far = teacher <= 0.25
    mid = ~near & ~far

    def band(mask: np.ndarray) -> float:
        if not np.any(mask):
            return float("nan")
        return float(error[mask].mean())

    row = {
        "mae": float(error.mean()),
        "near_mae": band(near),
        "mid_mae": band(mid),
        "far_mae": band(far),
        "spearman": spearman(student, teacher),
        "round_trip_mae": float(np.mean(np.abs(teacher - round_trip(teacher)))),
        "constant_mae": float(np.mean(np.abs(constant - teacher))),
        "reversal": float(spearman(student, teacher) < 0),
        "shift_px": view_shift_error(student, teacher),
        "boundary_f1": boundary_f1(student, teacher),
        "teacher_grid_ratio": grid_ratio(teacher_head),
        **signed_contrast(student, teacher),
    }
    if head is not None and head.shape == (HEAD_H, HEAD_W):
        row["student_grid_ratio"] = grid_ratio(head)
        row["head_low_rail"] = float(np.mean(head < 1e-5))
        row["head_high_rail"] = float(np.mean(head > 1.0 - 1e-5))
    else:
        row["student_grid_ratio"] = float("nan")
        row["head_low_rail"] = float("nan")
        row["head_high_rail"] = float("nan")
    return row


def predict_pair(
    model: torch.nn.Module,
    rgb: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    head = raw_head(model, rgb, device)
    if head.shape == (INPUT_H, INPUT_W):
        return np.clip(head, 0.0, 1.0), head
    lifted = F.interpolate(
        torch.from_numpy(head)[None, None],
        size=(INPUT_H, INPUT_W),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    return np.clip(lifted, 0.0, 1.0), head
