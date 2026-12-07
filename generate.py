#!/usr/bin/env python3
"""Quick CLI to test Qwen4-35B-A3B-4bit on MLX with (or without) the ThaiHead output-head repair.

Example:
    python generate.py --prompt "อธิบายเรื่องเงินเฟ้อแบบเข้าใจง่าย"
    python generate.py --no-thai-head --prompt "อธิบายเรื่องเงินเฟ้อแบบเข้าใจง่าย"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import qwen4_thai_head as th


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a single Qwen4 MLX generation with ThaiHead enabled.")
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit", help="HF repo id or local MLX snapshot path")
    ap.add_argument("--prompt", required=True, help="User prompt in Thai (or any language)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--thai-head-artifact", type=Path, default=th.ARTIFACT)
    ap.add_argument("--no-thai-head", action="store_true", help="Disable ThaiHead for A/B comparison")
    args = ap.parse_args()

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(args.model)
    if not args.no_thai_head:
        meta = th.install_thai_head(model, artifact=args.thai_head_artifact)
        print(f"[qwen4-mlx-thai-head] installed {meta['version']} (rank 3)\n", flush=True)

    messages = [{"role": "user", "content": args.prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=args.temp)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, sampler=sampler, verbose=True)
    print("\n--- OUTPUT ---\n" + out)


if __name__ == "__main__":
    main()
