"""Thai output-head repair for Qwen4 (stray Chinese/foreign script and glued Latin inside Thai text).

Idea and data are from Chanwit Kaewkasi (centillex, Apache-2.0): ``centillex/Qwen4-35B-A3B-TH-GGUF``, the Wisp program
``qwen4_thai_fix.wisp`` v3.3-rank3. It repairs only the last layer: logits' = logits + B @ (A @ h) with

* ``A`` [3, 2048], a closed-form ridge detector solved from their calibration activations (``th_prose``, ``th_post_think``,
  ``bilingual_open``, ``controls``): row 0 = "writing Thai" (strict), row 1 = "writing Thai, but parentheses / quotes that
  ask for a foreign gloss are allowed", row 2 = "just left <think>" (blocks untagged reasoning at the answer opening);
* ``B`` [248320, 3], a per-token penalty built from the token's script (Hanzi, Cyrillic, Khmer, Vietnamese, glued ASCII
  subwords, English prose words...) plus a small boost for Thai words whose output row is under-normed.

They merge B A into bf16 weights. Here the weights are 4-bit, where a rank-3 delta would mostly round away, so the same
sum is applied at run time instead (``ThaiHead``): two thin matmuls, no change to the quantized weights, nothing to retrain.

``build()`` makes ``thai_head.npz`` (A, B) once; the server only loads it. ``B`` needs the per-row norms of ``lm_head``;
the original is bf16, ours is dequantized 4-bit, so a few Thai-boost entries differ slightly from the published build.
"""
from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from qwen4_thai_tables import (BARE_1CHAR_BLOCK, CAMEL_ALLOW, CAPS_BARE_ALLOW, COT_GUARD, EN_STARTERS, SEA_ASCII,
                               TECH_ALLOW)

VERSION = "v3.3-rank3"
LAMBDA = 16000.0
HIDDEN = 2048
ACTIVATIONS_SHA256 = "ced875a0b07c0b58220ef2c7354e7ac98af21e8eada3a20eaa127e41f0a723ff"
SPECIAL_FROM = 248044  # ids from here on are special/control tokens
ARTIFACT = Path(__file__).resolve().parent / "qwen4_thai_head.npz"


class ThaiHeadError(RuntimeError):
    pass


# --- GPT-2 byte-level table -------------------------------------------------------------------------------------

def _gpt2_table() -> list[str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    by_byte = dict(zip(bs, cs))
    return [chr(by_byte[b]) for b in range(256)]


GPT2 = _gpt2_table()
_BYTE_OF = {ch: b for b, ch in enumerate(GPT2)}
_WS = (32, 9, 10, 13)


# --- script classes (code points) -------------------------------------------------------------------------------

def _is_han(cp: int) -> bool:
    return (19968 <= cp <= 40959 or 13312 <= cp <= 19903 or 131072 <= cp <= 195103
            or 63744 <= cp <= 64255 or 11904 <= cp <= 12287)


def _is_hard_foreign(cp: int) -> bool:
    return ((1024 <= cp <= 1423 and cp != 1417) or 1425 <= cp <= 3572 or 3712 <= cp <= 4351 or 4608 <= cp <= 6143
            or 43072 <= cp <= 44031 or 64285 <= cp <= 65023 or 65136 <= cp <= 65278)


def _is_bi_foreign(cp: int) -> bool:
    return ((192 <= cp <= 687 and cp not in (215, 247)) or cp in (170, 186, 711) or 768 <= cp <= 879
            or 4352 <= cp <= 4607 or 7680 <= cp <= 7935 or cp == 12293
            or (12352 <= cp <= 12799 and cp not in (12444, 12539)) or 40960 <= cp <= 42191 or 44032 <= cp <= 55215
            or 65313 <= cp <= 65338 or 65345 <= cp <= 65370 or 65382 <= cp <= 65500)


def _decode_utf8(rb: list[int]) -> tuple[bool, list[int]]:
    """Strict RFC 3629 decode as the Wisp program does; (ok, code points decoded before a failure)."""
    cps: list[int] = []
    pos, n = 0, len(rb)
    while pos < n:
        b0 = rb[pos]
        if b0 < 128:
            cps.append(b0)
            pos += 1
        elif 194 <= b0 <= 223:
            if pos + 1 < n and 128 <= rb[pos + 1] <= 191:
                cps.append((b0 - 192) * 64 + (rb[pos + 1] - 128))
                pos += 2
            else:
                return False, cps
        elif 224 <= b0 <= 239:
            if pos + 2 < n and 128 <= rb[pos + 1] <= 191 and 128 <= rb[pos + 2] <= 191:
                b1 = rb[pos + 1]
                if (b0 == 224 and b1 < 160) or (b0 == 237 and b1 > 159):
                    return False, cps
                cps.append((b0 - 224) * 4096 + (b1 - 128) * 64 + (rb[pos + 2] - 128))
                pos += 3
            else:
                return False, cps
        elif 240 <= b0 <= 244:
            if pos + 3 < n and all(128 <= rb[pos + k] <= 191 for k in (1, 2, 3)):
                b1 = rb[pos + 1]
                if (b0 == 240 and b1 < 144) or (b0 == 244 and b1 > 143):
                    return False, cps
                cps.append((b0 - 240) * 262144 + (b1 - 128) * 4096 + (rb[pos + 2] - 128) * 64 + (rb[pos + 3] - 128))
                pos += 4
            else:
                return False, cps
        else:
            return False, cps
    return True, cps


# --- B: per-token penalties (port of build_thai_mask) ------------------------------------------------------------

def build_b(tokens: list[str], types: list[int], norms: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """``tokens`` are GPT-2 byte-level strings by id, ``types`` the GGUF token types (3 = control), ``norms`` the L2
    norm of every lm_head row. Returns B [V, 3] and category counts."""
    V = len(tokens)
    if len(types) != V or len(norms) != V:
        raise ThaiHeadError("tokens, types and norms must have the same length")
    B = np.zeros((V, 3), np.float32)
    st: Counter[str] = Counter()

    def put(i: int, c0: float | None = None, c1: float | None = None, c2: float | None = None) -> None:
        for col, val in ((0, c0), (1, c1), (2, c2)):
            if val is not None:
                B[i, col] = val

    for i, s in enumerate(tokens):
        if types[i] == 3 or i >= SPECIAL_FROM:
            if s == "<think>":
                put(i, c2=-4.5)
                st["cot"] += 1
            st["zero"] += 1
            continue
        if s in COT_GUARD:
            put(i, c2=-4.5)
            st["cot"] += 1
        L = len(s)
        if L == 0:
            st["zero"] += 1
            continue
        rb = [_BYTE_OF.get(ch, 255) for ch in s]
        if any(b in (192, 193) or b >= 245 for b in rb):
            put(i, c0=-6.0)
            st["bad_utf8"] += 1
            continue

        if all(b < 128 for b in rb):
            _ascii_token(i, s, rb, put, st)
            continue

        ok, cps = _decode_utf8(rb)
        if not ok:
            all_cont = all(128 <= b <= 191 for b in rb)
            is_th_lead = ((L == 1 and rb[0] == 224)
                          or (L == 2 and rb[0] == 224 and rb[1] in (184, 185))
                          or (L == 2 and rb[0] == 32 and rb[1] == 224)
                          or (L == 3 and rb[0] == 32 and rb[1] == 224 and rb[2] in (184, 185)))
            is_han_lead = (228 <= rb[0] <= 233) or (L >= 2 and rb[0] == 32 and 228 <= rb[1] <= 233)
            if all_cont or is_th_lead or rb[0] == 226 or rb[0] == 240:
                st["zero"] += 1
            elif is_han_lead:
                put(i, c1=-6.8, c2=-2.5)
                st["han"] += 1
            else:
                put(i, c0=-6.5)
                st["foreign"] += 1
            continue

        has_thai = has_han = has_hard = has_bi = False
        only_thai_or_ws = True
        thai_len = 0
        first_thai = 0
        for cp in cps:
            if 3584 <= cp <= 3711:
                has_thai = True
                if 3585 <= cp <= 3662:
                    if thai_len == 0:
                        first_thai = cp
                    thai_len += 1
                else:
                    only_thai_or_ws = False
            elif _is_han(cp):
                has_han = True
                only_thai_or_ws = False
            elif cp >= 128 and _is_hard_foreign(cp):
                has_hard = True
                only_thai_or_ws = False
            elif cp >= 128 and _is_bi_foreign(cp):
                has_bi = True
                only_thai_or_ws = False
            elif cp not in _WS:
                only_thai_or_ws = False
        if has_han:
            put(i, c1=-6.8, c2=-2.5)
            st["han"] += 1
        elif has_hard:
            put(i, c0=-7.5, c2=-2.5)
            st["foreign"] += 1
        elif has_bi:
            put(i, c0=-2.2, c1=-5.2, c2=-2.0)
            st["foreign"] += 1
        elif has_thai:
            nm = float(norms[i])
            valid_lead = 3585 <= first_thai <= 3630 or 3648 <= first_thai <= 3652
            if only_thai_or_ws and valid_lead and 2 <= thai_len <= 10 and 0.42 <= nm < 0.64:
                put(i, c1=min(0.30, 0.27 * (0.65 - nm) / 0.20))
                st["thai_boost"] += 1
            else:
                st["zero"] += 1
        else:
            st["zero"] += 1
    return B, dict(st)


def _ascii_token(i: int, s: str, rb: list[int], put: Any, st: Counter) -> None:
    L = len(rb)
    if (L >= 3 and rb[0] == 96 and rb[1] == 96 and rb[2] == 96) or (L >= 2 and rb[0] == 92):
        st["zero"] += 1
        return
    if s in CAMEL_ALLOW:
        st["zero"] += 1
        return
    lead_ws = rb[0] in _WS
    w0 = 0
    while w0 < L and rb[w0] in _WS:
        w0 += 1
    w1 = L - 1
    while w1 >= w0 and rb[w1] in _WS:
        w1 -= 1
    if w1 - w0 + 1 <= 0:
        st["zero"] += 1
        return
    n_alpha = n_upper = n_lower = n_digit = n_punct = 0
    first_is_upper = upper_after_first = False
    for k in range(w0, w1 + 1):
        b = rb[k]
        if 65 <= b <= 90:
            if n_alpha == 0 and k == w0:
                first_is_upper = True
            else:
                upper_after_first = True
            n_alpha += 1
            n_upper += 1
        elif 97 <= b <= 122:
            n_alpha += 1
            n_lower += 1
        elif 48 <= b <= 57:
            n_digit += 1
        else:
            n_punct += 1
    if n_alpha == 0:
        st["zero"] += 1
        return
    if rb[w0] == 39 and n_lower >= 1:  # contractions 's 're 'll
        put(i, c0=-4.5, c1=-1.8)
        st["glued"] += 1
        return
    if n_alpha == 1:
        if n_punct >= 1:
            is_math = (rb[w0] == 40 or rb[w1] == 41 or rb[w0] == 94 or rb[w0] == 95) and rb[w0] != 42
            if is_math:
                st["zero"] += 1
            else:
                put(i, c0=-5.5, c1=-2.0)
                st["glued"] += 1
        elif n_digit == 0:
            ch = GPT2[rb[w0]]
            if lead_ws and ch == "a":
                put(i, c0=-1.8, c1=-3.2)
                st["en_lower"] += 1
            elif lead_ws and ch == "A":
                put(i, c1=-1.0)
                st["en_title"] += 1
            elif not lead_ws and n_lower == 1 and ch in BARE_1CHAR_BLOCK:
                put(i, c0=-2.6, c1=-3.6)
                st["en_lower"] += 1
            else:
                st["zero"] += 1
        else:
            st["zero"] += 1
        return
    s_low = ""
    if 2 <= n_alpha <= 12 and n_digit == 0:
        chars = []
        for k in range(w0, w1 + 1):
            b = rb[k]
            if 65 <= b <= 90:
                chars.append(GPT2[b + 32])
            elif 97 <= b <= 122:
                chars.append(GPT2[b])
        s_low = "".join(chars)
    if s_low and n_lower > 0 and s_low in SEA_ASCII:
        put(i, c0=-6.5)
        st["sea_ascii"] += 1
        return
    is_simple_title = first_is_upper and not upper_after_first and n_upper == 1 and n_punct == 0 and n_digit == 0
    if n_upper >= 1 and n_lower >= 1 and not is_simple_title:  # camelCase
        put(i, c0=-4.4, c1=-1.6)
        st["camel"] += 1
        return
    if n_punct >= 1:
        if n_lower == 0 and 65 <= rb[w0] <= 90 and rb[w0] != 47 and rb[w0] != 40:
            st["zero"] += 1
        else:
            put(i, c0=-4.2, c1=-1.5)
            st["glued"] += 1
        return
    if n_lower == 0:  # ALL CAPS
        if lead_ws or (s_low and (s_low in TECH_ALLOW or s_low in CAPS_BARE_ALLOW)):
            st["zero"] += 1
        else:
            put(i, c0=-4.4, c1=-1.6)
            st["glued"] += 1
        return
    if n_upper == 0 and n_digit == 0:
        is_url = s_low in ("http", "https")
        if (lead_ws or is_url) and s_low and s_low in TECH_ALLOW:
            st["zero"] += 1
        elif s_low and s_low in EN_STARTERS:
            put(i, c0=-2.2, c1=-3.8) if lead_ws else put(i, c0=-3.5, c1=-4.5)
            st["en_lower"] += 1
        elif lead_ws:
            put(i, c0=-1.4, c1=-2.8)
            st["en_lower"] += 1
        else:
            put(i, c0=-3.0, c1=-4.2)
            st["en_lower"] += 1
        return
    if is_simple_title:
        if s_low and s_low in EN_STARTERS:
            put(i, c0=-2.4, c1=-4.0)
        elif lead_ws:
            put(i, c0=-1.0, c1=-2.4)
        else:
            put(i, c0=-3.8, c1=-1.5)
        st["en_title"] += 1
        return
    st["zero"] += 1


# --- A: closed-form ridge detector -------------------------------------------------------------------------------

def read_gguf_f32(path: Path) -> dict[str, np.ndarray]:
    """Minimal GGUF reader for float32 tensors (the calibration file holds nothing else)."""
    data = Path(path).read_bytes()
    if data[:4] != b"GGUF":
        raise ThaiHeadError(f"{path} is not a GGUF file")
    pos = 4
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, pos)
    pos += 20
    if version < 2:
        raise ThaiHeadError(f"unsupported GGUF version {version}")

    def u64() -> int:
        nonlocal pos
        (v,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        return v

    def string() -> str:
        nonlocal pos
        n = u64()
        out = data[pos:pos + n].decode("utf-8")
        pos += n
        return out

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(vtype: int) -> Any:
        nonlocal pos
        if vtype == 8:
            return string()
        if vtype == 9:
            (etype,) = struct.unpack_from("<I", data, pos)
            pos += 4
            count = u64()
            return [skip(etype) for _ in range(count)]
        n = sizes[vtype]
        raw = data[pos:pos + n]
        pos += n
        return int.from_bytes(raw, "little") if vtype in (0, 1, 2, 3, 4, 5, 7, 10, 11) else raw

    alignment = 32
    for _ in range(n_kv):
        key = string()
        (vtype,) = struct.unpack_from("<I", data, pos)
        pos += 4
        value = skip(vtype)
        if key == "general.alignment":
            alignment = int(value)
    infos = []
    for _ in range(n_tensors):
        name = string()
        (ndim,) = struct.unpack_from("<I", data, pos)
        pos += 4
        dims = [u64() for _ in range(ndim)]
        (ttype,) = struct.unpack_from("<I", data, pos)
        pos += 4
        offset = u64()
        infos.append((name, dims, ttype, offset))
    base = (pos + alignment - 1) // alignment * alignment
    out = {}
    for name, dims, ttype, offset in infos:
        if ttype != 0:
            raise ThaiHeadError(f"tensor {name} is not float32 (type {ttype})")
        count = int(np.prod(dims))
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=base + offset)
        out[name] = arr.reshape(list(reversed(dims))).astype(np.float64)
    return out


def solve_a(acts: dict[str, np.ndarray], lam: float = LAMBDA) -> tuple[np.ndarray, dict[str, float]]:
    """Port of ``solve_ridge_detector``; returns A [3, 2048] and the calibration numbers the program asserts on."""
    prose, post, bi, ctrl = (acts[k] for k in ("th_prose", "th_post_think", "bilingual_open", "controls"))
    for name, arr in (("th_prose", prose), ("th_post_think", post), ("bilingual_open", bi), ("controls", ctrl)):
        if arr.ndim != 2 or arr.shape[1] != HIDDEN:
            raise ThaiHeadError(f"activation set {name} must have width {HIDDEN}, got {arr.shape}")
    w0, w1, wb, wc = 1.0, 1.3, 4.5, 6.0
    rhs_th = prose.sum(0) * w0 + post.sum(0) * w1
    rhs_cot = post.sum(0) * w1
    eye = lam * np.eye(HIDDEN)
    hs = np.vstack([prose * np.sqrt(w0), post * np.sqrt(w1), ctrl * np.sqrt(wc)])
    a0 = np.linalg.solve(hs.T @ hs + eye, rhs_th)
    hb = np.vstack([prose * np.sqrt(w0), post * np.sqrt(w1), bi * np.sqrt(wb), ctrl * np.sqrt(wc)])
    a12 = np.linalg.solve(hb.T @ hb + eye, np.stack([rhs_th, rhs_cot], axis=1))
    A = np.vstack([a0[None, :], a12.T])
    n0, n1, nb = len(prose), len(post), len(bi)
    P = np.vstack([prose, post, bi, ctrl]) @ A.T
    rep = {
        "ch0_prose": float(P[:n0, 0].mean()),
        "ch0_bi_open": float(P[n0 + n1:n0 + n1 + nb, 0].mean()),
        "ch0_ctrl_mae": float(np.abs(P[n0 + n1 + nb:, 0]).mean()),
        "ch1_prose": float(P[:n0, 1].mean()),
        "ch1_post": float(P[n0:n0 + n1, 1].mean()),
        "ch1_bi_open_mae": float(np.abs(P[n0 + n1:n0 + n1 + nb, 1]).mean()),
        "ch1_ctrl_mae": float(np.abs(P[n0 + n1 + nb:, 1]).mean()),
    }
    # the published program's own gates
    if not (rep["ch0_prose"] > 0.85 and rep["ch0_ctrl_mae"] < 0.08):
        raise ThaiHeadError(f"strict channel failed calibration: {rep}")
    if not (rep["ch1_prose"] > 0.85 and rep["ch1_bi_open_mae"] < 0.15 and rep["ch1_ctrl_mae"] < 0.08):
        raise ThaiHeadError(f"bilingual-aware channel failed calibration: {rep}")
    return A, rep


# --- build the artifact from the model snapshot + calibration file ------------------------------------------------

def lm_head_row_norms(snapshot: Path, chunk: int = 16384) -> np.ndarray:
    """L2 norm of each dequantized lm_head row (the published build used the bf16 original)."""
    import mlx.core as mx

    cfg = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization") or cfg.get("text_config", {}).get("quantization") or {}
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard = mx.load(str(snapshot / index["lm_head.weight"]))
    w, scales, biases = shard["lm_head.weight"], shard["lm_head.scales"], shard["lm_head.biases"]
    bits, group = int(quant.get("bits", 4)), int(quant.get("group_size", 64))
    rows = w.shape[0]
    out = np.zeros(rows, np.float32)
    for start in range(0, rows, chunk):
        sl = slice(start, min(rows, start + chunk))
        deq = mx.dequantize(w[sl], scales[sl], biases[sl], group_size=group, bits=bits).astype(mx.float32)
        out[sl] = np.array(mx.sqrt((deq * deq).sum(axis=1)))
    return out


def load_vocab(snapshot: Path, vocab_size: int) -> tuple[list[str], list[int]]:
    tok = json.loads((snapshot / "tokenizer.json").read_text(encoding="utf-8"))
    tokens = [""] * vocab_size
    types = [1] * vocab_size
    for token, idx in tok["model"]["vocab"].items():
        if idx < vocab_size:
            tokens[idx] = token
    for added in tok.get("added_tokens", []):
        if added["id"] < vocab_size:
            tokens[added["id"]] = added["content"]
            types[added["id"]] = 3 if added.get("special") else 4
    return tokens, types


def build(snapshot: Path, activations: Path, out: Path = ARTIFACT) -> dict[str, Any]:
    digest = hashlib.sha256(Path(activations).read_bytes()).hexdigest()
    if digest != ACTIVATIONS_SHA256:
        raise ThaiHeadError(f"calibration file sha256 {digest} is not the published {ACTIVATIONS_SHA256}")
    A, rep = solve_a(read_gguf_f32(Path(activations)))
    norms = lm_head_row_norms(Path(snapshot))
    tokens, types = load_vocab(Path(snapshot), len(norms))
    B, counts = build_b(tokens, types, norms)
    meta = {"version": VERSION, "lambda": LAMBDA, "activations_sha256": digest, "vocab": int(B.shape[0]),
            "norm_source": "dequantized 4-bit lm_head", "calibration": rep, "counts": counts}
    np.savez(out, A=A.astype(np.float32), B=B, meta=np.array(json.dumps(meta)))
    return meta


def load_artifact(path: Path = ARTIFACT) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not Path(path).exists():
        raise ThaiHeadError(f"{path} is missing: run `python qwen4_thai_head.py build <model_snapshot> <activations.gguf>`")
    with np.load(path) as z:
        return z["A"], z["B"], json.loads(str(z["meta"]))


# --- run-time wrapper --------------------------------------------------------------------------------------------

def make_head(base: Any, A: np.ndarray, B: np.ndarray) -> Any:
    """Wrap an ``lm_head`` module: ``base(h) + (h @ A.T) @ B.T``. All lazy mlx ops (no eval, no host sync)."""
    import mlx.core as mx
    import mlx.nn as nn

    if A.shape != (3, HIDDEN) or B.shape[1] != 3:
        raise ThaiHeadError(f"unexpected artifact shapes A{A.shape} B{B.shape}")

    class ThaiHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base
            self.detect = mx.array(A.T)  # [2048, 3] fp32
            self.penalty = mx.array(B.T)  # [3, V] fp32

        def __call__(self, h: Any) -> Any:
            logits = self.base(h)
            delta = (h.astype(mx.float32) @ self.detect) @ self.penalty
            if h.shape[-2] == 1:  # decoding: keep fp32 so small Thai boosts are not rounded away
                return logits.astype(mx.float32) + delta
            return logits + delta.astype(logits.dtype)

    return ThaiHead()


def install_thai_head(model: Any, artifact: Path = ARTIFACT) -> dict[str, Any]:
    """Attach the rank-3 ThaiHead wrapper to ``model.lm_head`` in place and return artifact metadata."""
    A, B, meta = load_artifact(artifact)
    vocab = int(model.lm_head.weight.shape[0])
    if B.shape[0] != vocab:
        raise ThaiHeadError(
            f"thai_head artifact has {B.shape[0]} rows but model.lm_head has {vocab}: rebuild with "
            "`python qwen4_thai_head.py build <model_snapshot> <activations.gguf>`"
        )
    model.lm_head = make_head(model.lm_head, A, B)
    return meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build qwen4_thai_head.npz from an MLX Qwen4 snapshot + GGUF activations.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Solve A, build B, and write qwen4_thai_head.npz")
    b.add_argument("snapshot", type=Path, help="Local directory of the MLX Qwen4 model snapshot")
    b.add_argument("activations", type=Path, help="Calibration GGUF from centillex/Qwen4-35B-A3B-TH-GGUF")
    b.add_argument("--out", type=Path, default=ARTIFACT, help="Output .npz path (default: ./qwen4_thai_head.npz)")
    args = ap.parse_args()
    if args.cmd == "build":
        info = build(args.snapshot, args.activations, out=args.out)
        print(json.dumps(info, indent=2, ensure_ascii=False))
