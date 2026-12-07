# qwen4-mlx-thai-head

**ตัวแก้อาการ Qwen4-35B-A3B พิมพ์ภาษาไทยแล้วมีอักษรจีน/อักษรต่างชาติแทรก สำหรับเครื่อง Mac (Apple Silicon + MLX 4-bit)**

ดึงไปใช้งานกับ `mlx_lm.server` หรือ `mlx_lm.generate` ได้ทันทีด้วยไฟล์ปรับแต่งขนาดเพียง **3 MB** (`qwen4_thai_head.npz`) โดย **ไม่ต้องเทรนใหม่ ไม่ต้องแก้ไฟล์โมเดล 4-bit ไม่กิน RAM เพิ่ม และความเร็วไม่ตก**

---

## เครดิตต้นทาง (Upstream Credits)

โปรเจกต์นี้เป็นการนำแนวคิดและชุดข้อมูลเปิด (Apache-2.0) ของ **อ.ชาญวิทย์ แก้วกสิ (`centillex`)** มาปรับให้ทำงานแบบ **Runtime** บน **Apple Silicon MLX 4-bit**

- **แนวคิดต้นฉบับ, อัลกอริทึม Wisp v3.3-rank3 และข้อมูลสอบเทียบ (Apache-2.0):**
  อ.ชาญวิทย์ แก้วกสิ — [`centillex/Qwen4-35B-A3B-TH-GGUF`](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF)
- **เครื่องมือ Wisp (`centillex-labs`):**
  [`github.com/centillex-labs/wisp`](https://github.com/centillex-labs/wisp)
- **การทดสอบวัดผลภาษาไทยและรายงานถึงทีม Qwen4 โดยคุณ Panutat Tejasen:**
  [`QwenLM/Qwen4 Issue #15 Comment`](https://github.com/QwenLM/Qwen4/issues/15#issuecomment-7451773846)
- **LoRA จากชุมชนต่างประเทศที่นำมาอ้างอิงเปรียบเทียบ (`LPFchan`):**
  [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)

---

## ทำไมต้องทำแบบ Runtime แทนการ Merge เข้าน้ำหนัก 4-bit?

ต้นฉบับของ อ.ชาญวิทย์ ออกแบบมาสำหรับฝั่ง **GGUF** โดยนำเดลต้าปรับแต่ง `B · A` (rank-3) ไปผสมรวม (merge) ลงในน้ำหนัก `lm_head` แบบ **bf16** ก่อน quantize

แต่บน **MLX 4-bit** (`mlx-community/Qwen4-35B-A3B-4bit`) หากนำค่าปรับแต่งขนาดเล็กแบบ rank-3 ไปผสมลงในน้ำหนัก 4-bit โดยตรง ค่าละเอียดส่วนใหญ่จะถูกปัดเศษทิ้ง (round away)

โปรเจกต์นี้จึงใช้วิธี **ห่อชั้น `lm_head` ตอนรันไทม์** ด้วยสูตรคณิตศาสตร์เดียวกันเป๊ะ:

```text
logits' = lm_head(h) + (h @ A.T) @ B.T
```

- **`A` (`3 × 2,048`):** ตัวตรวจจับบริบทแบบ closed-form (Ridge regression จาก calibration activations ของต้นทาง) แยกได้ 3 สภาวะ: กำลังเขียนไทยล้วน / เขียนไทยแต่เปิดวงเล็บใส่วงศัพท์ต่างชาติได้ / เพิ่งจบช่วง `<think>`
- **`B` (`248,320 × 3`):** คะแนนปรับตามสคริปต์ของแต่ละโทเคน (กดอักษรจีน ซีริลลิก เขมร เวียดนาม และชิ้นส่วน ASCII ที่ติดคำไทย พร้อมดันคำไทยที่ norm ต่ำ)
- **แถมไฟล์ `qwen4_thai_head.npz` (3 MB)** ที่สร้างไว้แล้วสำหรับ `mlx-community/Qwen4-35B-A3B-4bit` พร้อมใช้งานทันที
- **ไม่กระทบ KV Cache / Prompt Cache:** ทำงานอยู่หลังชั้น `lm_head` จึงยัง reuse prefix cache ได้เต็มประสิทธิภาพ

---

## ผลทดสอบจริงบนเครื่อง Mac (MacBook Pro M5, `mlx-community/Qwen4-35B-A3B-4bit`)

| โหมดการทดสอบ (20 คำถามภาษาไทย) | คำตอบที่มีรอยรั่ว | อักษรจีนหลุด (ตัว) | จีนในช่วง `<think>` | ความเร็ว (tok/s) | RAM ที่ใช้ |
|---|---:|---:|---:|---:|---:|
| Production (`temp=0.1`, เปิด thinking) — **ก่อนแก้** | 17 / 20 | 386 | 8 / 20 | 39.3 | 18.39 GiB |
| Production (`temp=0.1`, เปิด thinking) — **เปิด `ThaiHead`** | **0 / 20** | **0** | **0 / 20** | **39.1** | **18.39 GiB** |
| Recommended (`temp=0.7`, ปิด thinking) — **ก่อนแก้** | 17 / 19 | 1,248 | — | 37.8 | 18.39 GiB |
| Recommended (`temp=0.7`, ปิด thinking) — **เปิด `ThaiHead`** | **0 / 20** | **0** | — | **39.2** | **18.39 GiB** |

**ผลตรวจตัวควบคุม (ผ่าน 6/6):**
- ขอคำแปลภาษาจีนในวงเล็บยังได้ `你好` ปกติ
- ถามเป็นภาษาจีน ตอบเป็นภาษาจีนได้ปกติ
- โค้ด, JSON, พาธไฟล์ และ Tool Call ทำงานครบปกติ
- คำศัพท์และชื่อเฉพาะภาษาอังกฤษในคำตอบไทยอยู่ครบ
- Prompt/Prefix Cache ยัง reuse ได้ **92%**

---

## วิธีติดตั้งและใช้งาน (macOS Apple Silicon)

### ความต้องการเบื้องต้น
เครื่อง Mac (Apple Silicon) ที่ติดตั้ง `mlx` และ `mlx-lm` เวอร์ชันที่รองรับ `qwen4_moe` (เช่น MLX >= 0.32.5) พร้อม `numpy`

```bash
git clone https://github.com/halochamp/qwen4-mlx-thai-head.git
cd qwen4-mlx-thai-head
```

### แบบที่ 1: รันเป็น OpenAI-Compatible Server แทน `mlx_lm.server` ได้เลย (คำสั่งเดียว)
```bash
python serve.py --model mlx-community/Qwen4-35B-A3B-4bit --host 127.0.0.1 --port 8080
```
*(ส่ง flag มาตรฐานของ `mlx_lm.server` ต่อท้ายได้ทั้งหมด และใส่ `--no-thai-head` เพื่อสลับเทียบแบบก่อน/หลังแก้ได้ทันที)*

### แบบที่ 2: ทดสอบรันผ่าน CLI เร็วๆ
```bash
python generate.py --prompt "อธิบายเรื่องเงินเฟ้อและผลกระทบต่อดอกเบี้ยบ้านแบบเข้าใจง่าย"
```

### แบบที่ 3: นำไปใช้ในโค้ด Python / MLX ของคุณเอง (แค่ 2 บรรทัด)
```python
from mlx_lm import load
from qwen4_thai_head import install_thai_head

model, tokenizer = load("mlx-community/Qwen4-35B-A3B-4bit")
install_thai_head(model)  # ห่อ model.lm_head ด้วย ./qwen4_thai_head.npz ทันที
```

---

## การสร้างไฟล์ `qwen4_thai_head.npz` ใหม่ (กรณีใช้ Snapshot หรือ Quant อื่น)

หากใช้โมเดล Qwen4 MLX เวอร์ชันอื่น สามารถดาวน์โหลดไฟล์ calibration activations จาก [`centillex/Qwen4-35B-A3B-TH-GGUF`](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF) แล้วสั่ง build ใหม่ได้ด้วยคำสั่ง:

```bash
python qwen4_thai_head.py build /path/to/local/qwen4-mlx-snapshot /path/to/activations.gguf
```

---

## สัญญาอนุญาต (License)

เผยแพร่ภายใต้ **Apache License 2.0** (ดูรายละเอียดใน [`LICENSE`](LICENSE) และ [`NOTICE`](NOTICE)) ตามสัญญาอนุญาตเดียวกับต้นทาง `centillex/Qwen4-35B-A3B-TH-GGUF`
