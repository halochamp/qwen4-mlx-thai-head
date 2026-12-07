# qwen4-mlx-thai-head

**Runtime Thai output-head repair for `Qwen4-35B-A3B-4bit` on Apple Silicon (MLX) — eliminates stray Chinese / foreign-script leaks in Thai answers with zero retraining, zero weight edits, and zero speed/memory penalty.**

ตัวแก้อาการ **Qwen4-35B-A3B พิมพ์ภาษาไทยแล้วมีอักษรจีน/อักษรต่างชาติแทรก** สำหรับคนใช้ **Mac (Apple Silicon + MLX 4-bit)** — โหลดไปรันกับ `mlx_lm.server` หรือ `mlx_lm.generate` ได้ทันทีด้วยไฟล์ปรับแต่งขนาดเพียง **3 MB** (`qwen4_thai_head.npz`)

---

## Credits & Upstream Attribution / เครดิตต้นทาง

This repository is an **MLX 4-bit runtime adaptation** of the original rank-3 output-head repair created by **Chanwit Kaewkasi (`centillex`)**, Apache-2.0:

- **Original idea, Wisp v3.3-rank3 algorithm & calibration data (Apache-2.0):**
  [Chanwit Kaewkasi (`centillex/Qwen4-35B-A3B-TH-GGUF`)](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF)
- **Wisp toolkit (`centillex-labs`):**
  [github.com/centillex-labs/wisp](https://github.com/centillex-labs/wisp)
- **Thai benchmark & Qwen4 upstream issue report by Panutat Tejasen:**
  [QwenLM/Qwen4 Issue #15 Comment](https://github.com/QwenLM/Qwen4/issues/15#issuecomment-7451773846)
- **Community LoRA reference (`LPFchan`):**
  [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)

---

## Why Runtime Wrapper Instead of Merging into 4-bit Weights?

The upstream GGUF build merges the rank-3 delta `B @ A` directly into **bf16** `lm_head` weights before quantization. On **MLX 4-bit** (`mlx-community/Qwen4-35B-A3B-4bit`), merging a small rank-3 delta directly into quantized 4-bit weights causes most of the fine adjustments to round away.

Instead, `qwen4_thai_head.py` wraps `model.lm_head` **at runtime** using the exact same formula:

```text
logits' = lm_head(h) + (h @ A.T) @ B.T
```

- **`A` (`3 × 2048`):** closed-form Ridge detector solved from upstream calibration activations (`th_prose`, `th_post_think`, `bilingual_open`, `controls`).
- **`B` (`248,320 × 3`):** per-token script penalties (Hanzi, Cyrillic, Khmer, Vietnamese, glued ASCII subwords, etc.) plus a gentle boost for under-normed Thai tokens.
- **3 MB pre-built artifact (`qwen4_thai_head.npz`)** is included in this repo for `mlx-community/Qwen4-35B-A3B-4bit`.
- **Zero KV-cache impact:** operates strictly after `lm_head`, so prompt/prefix caching continues working untouched.

---

## Measured Results (MacBook Pro M5, `mlx-community/Qwen4-35B-A3B-4bit`)

| Mode (20 Thai prompts) | Leaky Answers | Stray Hanzi Chars | Hanzi in `<think>` | Decode Speed | Resident RAM |
|---|---:|---:|---:|---:|---:|
| Production (`temp=0.1`, thinking ON) — **Before** | 17 / 20 | 386 | 8 / 20 | 39.3 tok/s | 18.39 GiB |
| Production (`temp=0.1`, thinking ON) — **With `ThaiHead`** | **0 / 20** | **0** | **0 / 20** | **39.1 tok/s** | **18.39 GiB** |
| Recommended (`temp=0.7`, thinking OFF) — **Before** | 17 / 19 | 1,248 | — | 37.8 tok/s | 18.39 GiB |
| Recommended (`temp=0.7`, thinking OFF) — **With `ThaiHead`** | **0 / 20** | **0** | — | **39.2 tok/s** | **18.39 GiB** |

Control checks (**6/6 passed**): Chinese glosses inside parentheses (`你好`) still work when asked, Chinese-to-Chinese answers work normally, English/code/JSON/file paths/tool calls remain intact, and prefix cache reuse stays at **92%**.

---

## Quickstart (macOS Apple Silicon)

### Prerequisites
Requires an Apple Silicon Mac with `mlx` + `mlx-lm` that supports `qwen4_moe` (e.g., MLX >= 0.32.5 + `mlx-lm` with Qwen4 support) and `numpy`.

```bash
git clone https://github.com/halochamp/qwen4-mlx-thai-head.git
cd qwen4-mlx-thai-head
```

### Option 1: Drop-in OpenAI-Compatible Server (`mlx_lm.server`)
```bash
python serve.py --model mlx-community/Qwen4-35B-A3B-4bit --host 127.0.0.1 --port 8080
```
All standard `mlx_lm.server` flags are forwarded as-is. Add `--no-thai-head` if you want to A/B test against the raw model.

### Option 2: Quick CLI Test (`generate.py`)
```bash
python generate.py --prompt "อธิบายเรื่องเงินเฟ้อและผลกระทบต่อดอกเบี้ยบ้านแบบเข้าใจง่าย"
```

### Option 3: Use Inside Your Own Python / MLX Code (2 lines)
```python
from mlx_lm import load
from qwen4_thai_head import install_thai_head

model, tokenizer = load("mlx-community/Qwen4-35B-A3B-4bit")
install_thai_head(model)  # wraps model.lm_head in place using ./qwen4_thai_head.npz
```

---

## Rebuilding `qwen4_thai_head.npz` (Optional)

If you use a different Qwen4 MLX snapshot or quantization whose `lm_head` norms or vocab differ, download the calibration GGUF from [`centillex/Qwen4-35B-A3B-TH-GGUF`](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF) and rebuild:

```bash
python qwen4_thai_head.py build /path/to/local/qwen4-mlx-snapshot /path/to/activations.gguf
```

---

## License

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)), matching the upstream license of `centillex/Qwen4-35B-A3B-TH-GGUF`.
