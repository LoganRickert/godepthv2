"""Export a GoDepthV2 PyTorch checkpoint to static FP32 ONNX (opset 18)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from godepthv2.geometry import INPUT_H, INPUT_W
from godepthv2.variants import build, fold_batchnorm


def export_onnx(checkpoint: Path, output: Path, arch: str | None = None) -> int:
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kind = str(arch or state.get("arch", "v2"))
    model = build(kind).eval()
    model.load_state_dict(state["model"])
    if any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()):
        model = fold_batchnorm(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, INPUT_H, INPUT_W)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        opset_version=18,
        input_names=["image"],
        output_names=["depth"],
        dynamo=False,
    )
    with torch.no_grad():
        out = model(dummy)
    size = output.stat().st_size
    print(f"wrote {output} ({size} bytes) arch={kind} output={tuple(out.shape)}")
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GoDepthV2 to static FP32 ONNX opset 18.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default=None, help="Override architecture name if absent from checkpoint.")
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.output, args.arch)


if __name__ == "__main__":
    main()
