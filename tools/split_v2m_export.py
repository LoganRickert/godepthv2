"""Apply the 4-group s5b depthwise split to GoDepthV2M, verify FP32 parity, and export ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from godepthv2.geometry import INPUT_H, INPUT_W
from godepthv2.variants import build, fold_batchnorm, split_v2m_depthwise


def main() -> None:
    parser = argparse.ArgumentParser(description="Split GoDepthV2M s5b depthwise into K magnitude groups and export ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to godepth-v2m.pt.")
    parser.add_argument("--output", type=Path, required=True, help="Destination ONNX file.")
    parser.add_argument("--ratio", type=float, default=4.0, help="Max-to-min weight ratio per magnitude group (default 4.0 gives 4 groups).")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base = build(str(state.get("arch", "v2m"))).eval()
    base.load_state_dict(state["model"])
    ref_model_unfolded = build(str(state.get("arch", "v2m"))).eval()
    ref_model_unfolded.load_state_dict(state["model"])
    ref_model = fold_batchnorm(ref_model_unfolded)

    split_model, widths = split_v2m_depthwise(base, ratio=args.ratio)
    split_model.eval()
    torch.manual_seed(0)
    probe = torch.rand(1, 3, INPUT_H, INPUT_W)
    with torch.no_grad():
        ref = ref_model(probe)
        got = split_model(probe)
    max_diff = float((ref - got).abs().max().item())
    print(f"split widths={widths} fp32_max_abs_diff={max_diff:.3e}")
    if max_diff > 1e-4:
        raise SystemExit(f"split FP32 parity failed: max_diff={max_diff}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        split_model,
        probe,
        str(args.output),
        opset_version=18,
        input_names=["image"],
        output_names=["depth"],
        dynamo=False,
    )
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
