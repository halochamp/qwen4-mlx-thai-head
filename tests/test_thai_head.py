#!/usr/bin/env python3
"""Standalone unit tests for qwen4-mlx-thai-head (no model weights required)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import qwen4_thai_head as th
import serve


class ArtifactTests(unittest.TestCase):
    def test_bundled_artifact_loads_with_expected_shapes(self) -> None:
        A, B, meta = th.load_artifact()
        self.assertEqual(A.shape, (3, th.HIDDEN))
        self.assertEqual(B.shape[1], 3)
        self.assertEqual(B.shape[0], meta["vocab"])
        self.assertEqual(meta["version"], th.VERSION)
        self.assertEqual(meta["activations_sha256"], th.ACTIVATIONS_SHA256)


class WrapperMathTests(unittest.TestCase):
    def test_make_head_matches_exact_rank3_formula(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        vocab = 16
        base = nn.Linear(th.HIDDEN, vocab, bias=False)
        rng = np.random.default_rng(42)
        A = rng.normal(scale=0.05, size=(3, th.HIDDEN)).astype(np.float32)
        B = rng.normal(scale=0.1, size=(vocab, 3)).astype(np.float32)
        head = th.make_head(base, A, B)

        h = mx.array(rng.normal(size=(1, 1, th.HIDDEN)).astype(np.float32))
        got = np.array(head(h))
        expected = np.array(base(h).astype(mx.float32)) + (np.array(h) @ A.T) @ B.T
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_install_thai_head_rejects_vocab_mismatch(self) -> None:
        import mlx.nn as nn

        class DummyModel:
            lm_head = nn.Linear(th.HIDDEN, 128, bias=False)

        with self.assertRaisesRegex(th.ThaiHeadError, "rebuild"):
            th.install_thai_head(DummyModel())


class ServeArgParsingTests(unittest.TestCase):
    def test_wrapper_strips_its_flags_and_forwards_mlx_lm_flags(self) -> None:
        w, fwd = serve.parse_wrapper_args(
            ["--no-thai-head", "--model", "mlx-community/Qwen4-35B-A3B-4bit", "--port", "8080"]
        )
        self.assertTrue(w.no_thai_head)
        self.assertEqual(fwd, ["--model", "mlx-community/Qwen4-35B-A3B-4bit", "--port", "8080"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
