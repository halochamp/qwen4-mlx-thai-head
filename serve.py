#!/usr/bin/env python3
"""Drop-in ``mlx_lm.server`` launcher with Qwen4 ThaiHead runtime output-head repair enabled.

Example:
    python serve.py --model mlx-community/Qwen4-35B-A3B-4bit --host 127.0.0.1 --port 8080

All standard ``mlx_lm.server`` flags are forwarded unchanged. Pass ``--no-thai-head`` to A/B test
against the unmodified model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import qwen4_thai_head as th


def parse_wrapper_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--thai-head-artifact",
        type=Path,
        default=th.ARTIFACT,
        help="Path to qwen4_thai_head.npz (default: bundled ./qwen4_thai_head.npz)",
    )
    parser.add_argument(
        "--no-thai-head",
        action="store_true",
        help="Disable ThaiHead wrapper (useful for A/B comparison)",
    )
    return parser.parse_known_args(list(argv))


def patch_mlx_load_model(utils_module, artifact: Path) -> None:
    """Wrap ``mlx_lm.utils.load_model`` so ``ThaiHead`` is attached automatically after load."""
    original = utils_module.load_model

    def patched(*args, **kwargs):
        model, config = original(*args, **kwargs)
        meta = th.install_thai_head(model, artifact=artifact)
        vocab = int(model.lm_head.base.weight.shape[0])
        print(
            f"[qwen4-mlx-thai-head] installed {meta['version']} (rank 3, vocab {vocab}) from {artifact.name}",
            flush=True,
        )
        return model, config

    utils_module.load_model = patched


def main(argv: Sequence[str] | None = None) -> None:
    raw = sys.argv[1:] if argv is None else list(argv)
    wrapper_args, forward_args = parse_wrapper_args(raw)

    import mlx_lm.utils as mlx_utils
    from mlx_lm import server

    if not wrapper_args.no_thai_head:
        patch_mlx_load_model(mlx_utils, wrapper_args.thai_head_artifact)
    else:
        print("[qwen4-mlx-thai-head] disabled via --no-thai-head", flush=True)

    sys.argv = ["mlx_lm.server", *forward_args]
    server.main()


if __name__ == "__main__":
    main()
