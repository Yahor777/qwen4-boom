---
license: apache-2.0
base_model: wolledotai/Qwen4-35B-A3B-TableFree
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - moe
  - gguf
  - table-free
  - qad
  - vision
  - mtp
---

# Qwen4-35B-A3B-TableFree-GGUF

**`Qwen4-35B-A3B` without the 41 GB lookup table — 15.5 GB single file.**

**[WolleAI](https://wolle.ai)** &nbsp;·&nbsp; **[BF16 Base](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree)** &nbsp;·&nbsp; **[X Thread](https://x.com/grdotbio/status/2131421996013490547)**

Quantized from **[`wolledotai/Qwen4-35B-A3B-TableFree`](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree)** via custom Intact-Teacher Quantization-Aware Distillation (not standard PTQ). Single-file drop-in for stock `llama.cpp` — no second sidecar file, no `--ple` flag, with native Vision (`mmproj-BF16.gguf`) and Dec 7 MTP intact *(MTP uses `0 MiB` VRAM unless enabled)*.

- **`Q3_K_XL` (`15.52 GB`):** `13.69 GiB` VRAM (`14.06 GiB` w/ MTP-2), `−99%` CPU RAM (`0.40 GiB` vs `39.1 GiB`), **7.3× smaller** than Stock BF16, **2.0× smaller** than Unsloth `UD-Q3_K_XL`, **`98.75%` matched recovery** (`90.0%` AIME 2025, `94.0%` ChartQA, `86.4%` GPQA-D), **`1.83×` faster** on the same GPU (`232 tok/s` median / `274` peak on a single RTX 4090). Fits **16 GB GPUs & 24 GB+ Macs**.
- **Full Lineup:** Also includes `Q4_K_XL` (`22.08 GB`, custom QAD), `Q8_K_XL` (`40.81 GB`), and `mmproj-BF16.gguf` (`0.90 GB`).

The entire project — the table-free BF16 base ([`TableFree`](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree)), these custom-QAD quants, and full benchmarks — was completed for **under $150 in RunPod compute**.

![Stock vs TableFree BF16 vs TableFree Q3_K_XL](./assets/01_showdown.png)

---

## Files

| File | Disk | GPU VRAM | Fits On | Notes |
|---|---:|---:|---|---|
| **`wolle-one-checkpoint-Q3_K_XL.gguf`** | **15.52 GB** | **13.69 GiB** *(14.06 MTP)* | **16 GB GPU / 24 GB+ Mac** | Custom Intact-Teacher QAD · zero 2-bit tensors |
| **`wolle-one-checkpoint-Q4_K_XL.gguf`** | **22.08 GB** | **19.61 GiB** | **24 GB GPU / 32 GB+ Mac** | Custom Intact-Teacher QAD (`14.1 GB` smaller than Unsloth Q4) |
| **`wolle-one-checkpoint-Q8_K_XL.gguf`** | **40.81 GB** | **37.05 GiB** | **48 GB+ GPU / 64 GB+ Mac** | Near-lossless 8-bit (`PPL 4.762`, `Top-1 96.8%`) |
| **`mmproj-BF16.gguf`** | **0.90 GB** | **0.84 GiB** | Any above | Untouched 334-tensor Qwen4 Vision encoder |

*(BF16 safetensors base for vLLM, transformers, fine-tuning & RL: [`wolledotai/Qwen4-35B-A3B-TableFree`](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree).)*

---

## Benchmarks

![Quality & Speed Benchmarks](./assets/02_benchmarks_speed.png)

<details>
<summary><strong>Full Benchmark Table, Methodology & Tradeoffs</strong></summary>

| Model | Total Disk | CPU PLE RAM | Same-GPU MTP-2 | AIME 2025 (30) | ChartQA Vision (100) | 2-Suite Avg |
|---|---:|---:|---:|---:|---:|---:|
| Stock Qwen4 BF16 (+41 GB PLE) | 112.81 GB | 39.1 GiB | 110.1 tok/s (`1.00×`) | **93.3%** (28/30) | 93.0% (93/100) | **93.2%** |
| TableFree BF16 (Ours) | 71.81 GB | 0.97 GiB | 161.7 tok/s (`1.47×`) | — | 93.0% (93/100) | — |
| **TableFree `Q3_K_XL` (Ours)** | **15.52 GB** | **0.40 GiB** | **201.1 tok/s (`1.83×`)** | **90.0%** (27/30) | **94.0%** (94/100) | **92.0% (`98.75%`)** |

*Matched apples-to-apples evals & relative speeds measured back-to-back on the same GPU via stock `llama.cpp` (`9aeaa88`), `--reasoning-effort high`, `65,536` cap, `seed=101`, `gt65k=0`. Additional `Q3_K_XL` suites: **GPQA-Diamond `84.0%`** (`84/100`) / **`86.4%`** across 184 items (vs Stock official `86.9%`), **LiveCodeBench v6 `56.7%`** (`17/30`), **AIME bonus seed `96.3%`** (`26/27` completed). `Q4_K_XL` scored **91.0%** on ChartQA-100 (`164.1 tok/s`) and **169/200 (84.5%)** on the matched 5-suite eval (vs `Q3_K_XL` **`170/200 = 85.0%`** and standard 4-bit PTQ `167/200 = 83.5%`).*

**Tradeoff:** Obscure closed-book proper-noun trivia drops without the 41 GB table (`TriviaQA 80.2% → 57.3%` in BF16), while reasoning, math, vision, coding, and tool-grounded agentic work stay near-lossless.

</details>

---

## Method & Footprint

Removing Qwen4's Layer-2 PLE table zero-shot breaks the model (`PPL 4.6 → 30.8`), and standard 3-bit PTQ heavily degrades MoE reasoning. First, custom two-stage surgical distillation absorbed the table into [`TableFree BF16`](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree) while keeping Vision and Dec 7 MTP untouched (`PPL 4.76`). Then, instead of PTQ, `Q4_K_XL` and `Q3_K_XL` were built via custom progressive Intact-Teacher QAD and surgical tensor optimization with zero 2-bit tensors (`PPL 4.82` Q4 / `4.92` Q3) — beating standard 4-bit PTQ at 3-bit size.

![Real Footprint Comparison](./assets/03_footprint.png)

---

## Credits

Built by **[gr.bio](https://gr.bio)** at **[WolleAI](https://wolle.ai)**.  
Thanks to the **[Qwen team](https://huggingface.co/Qwen)** for releasing `Qwen4-35B-A3B` under Apache 2.0.