"""Verify release checkpoints load on CPU, produce expected depth shapes, and match ONNX exports."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from godepthv2.geometry import INPUT_H, INPUT_W
from godepthv2.model import parameter_count
from godepthv2.variants import build, fold_batchnorm, load_checkpoint, split_v2m_depthwise

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"

SPECS = [
    ("godepth-v2.pt", "v2", 1_570_865, (1, 1, 128, 88)),
    ("godepth-v2m.pt", "v2m", 1_195_713, (1, 1, 128, 88)),
    ("godepth-v2s.pt", "v2s", 568_441, (1, 1, 64, 44)),
]


class TestReleaseWeights(unittest.TestCase):
    def test_release_checkpoints_forward(self) -> None:
        torch.manual_seed(0)
        probe = torch.rand(1, 3, INPUT_H, INPUT_W)
        for filename, expected_arch, expected_params, expected_shape in SPECS:
            with self.subTest(checkpoint=filename):
                path = WEIGHTS / filename
                self.assertTrue(path.exists(), f"missing release weight {path}")
                model, arch, meta = load_checkpoint(path, map_location="cpu")
                self.assertEqual(arch, expected_arch)
                self.assertEqual(parameter_count(model), expected_params)
                self.assertEqual(meta.get("init"), "random")
                with torch.no_grad():
                    out = model(probe)
                self.assertEqual(tuple(out.shape), expected_shape)
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertGreaterEqual(float(out.min()), 0.0)
                self.assertLessEqual(float(out.max()), 1.0)

    def test_v2m_four_group_split_fp32_parity(self) -> None:
        model, arch, _meta = load_checkpoint(WEIGHTS / "godepth-v2m.pt", map_location="cpu")
        self.assertEqual(arch, "v2m")
        ref_model = build("v2m").eval()
        ref_model.load_state_dict(model.state_dict())
        ref_model = fold_batchnorm(ref_model)

        split_model, widths = split_v2m_depthwise(model, ratio=4.0)
        split_model.eval()
        self.assertEqual(widths, [454, 304, 8, 2])

        torch.manual_seed(1)
        probe = torch.rand(1, 3, INPUT_H, INPUT_W)
        with torch.no_grad():
            ref = ref_model(probe)
            got = split_model(probe)
        self.assertLess(float((ref - got).abs().max()), 1e-5)

    def test_onnx_matches_pytorch(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime not installed")
        torch.manual_seed(2)
        probe = torch.rand(1, 3, INPUT_H, INPUT_W)
        for pt_name, onnx_name in (("godepth-v2.pt", "godepth-v2.onnx"), ("godepth-v2m.pt", "godepth-v2m.onnx")):
            with self.subTest(onnx=onnx_name):
                model, _arch, _meta = load_checkpoint(WEIGHTS / pt_name, map_location="cpu")
                sess = ort.InferenceSession(str(WEIGHTS / onnx_name), providers=["CPUExecutionProvider"])
                with torch.no_grad():
                    expected = model(probe).numpy()
                got = sess.run(None, {sess.get_inputs()[0].name: probe.numpy()})[0]
                self.assertLess(float(np.max(np.abs(expected - got))), 1e-5)

    def test_espdl_artifacts_present(self) -> None:
        v2_espdl = WEIGHTS / "godepth-v2.espdl"
        v2m_espdl = WEIGHTS / "godepth-v2m-split.espdl"
        self.assertTrue(v2_espdl.exists() and v2_espdl.stat().st_size > 1_000_000)
        self.assertTrue(v2m_espdl.exists() and v2m_espdl.stat().st_size > 1_000_000)


if __name__ == "__main__":
    unittest.main()
