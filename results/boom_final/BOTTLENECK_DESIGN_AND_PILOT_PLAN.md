# Qwen4-35B-A3B Bottleneck Design & Small Pilot Plan (Milestone 5)

> **Evidence boundary:** All trace, oracle, and GGUF/MCT1 measurements below are **Linux/CUDA Tesla T4 research evidence (`NOT_RX570`)** plus exact static GGUF tensor accounting. No Windows/RX570/Vulkan wall-time split is fabricated. `RELEASE_GO` is **not** declared.

---

## 1. Proved Physical Failure of Ordinary Caching (Stop Tuning Cache)

From 6 diverse greedy MCT1 traces (`cal_math`, `cal_code`, `cal_en`, `held_math`, `held_code`, `held_multilingual`, 112 tokens each, `--no-warmup`, `cache=512, share=0.5` on T4 CUDA):

| Cache Capacity | LRU Mean Miss (MB/tok) | LFU Mean Miss (MB/tok) | **Belady Offline Oracle Mean (MB/tok)** | Belady Min–Max (MB/tok) | Ratio vs `1 MB/tok` Budget |
|---:|---:|---:|---:|---:|---:|
| 256 MiB | 358.11 (0.00% hit) | 358.11 (0.00% hit) | **186.34** | 156.26–209.62 | **156×–210× OVER** |
| 512 MiB | 201.25 (43.80% hit) | 266.58 (25.56% hit) | **129.32** | 98.58–146.53 | **99×–147× OVER** |
| 1024 MiB | 133.96 (62.59% hit) | 185.66 (48.16% hit) | **84.23** | 63.88–96.03 | **64×–96× OVER** |
| 1536 MiB | 101.60 (71.63% hit) | 132.29 (63.06% hit) | **64.11** | 50.80–71.67 | **51×–72× OVER** |

- **Strict SSD budget math:** `100 MB/s SSD ÷ 100 tok/s = 1.00 MB/token` maximum physical SSD read across **all** components.
- **Result:** Even an **impossible future-knowing Belady oracle** on routed experts alone misses **`50.80–71.67 MB/tok`** at 1536 MiB (already exceeding the 3 GiB VRAM strict cap) and **`98.58–146.53 MB/tok`** at 512 MiB.
- **Cross-split static pinning:** Pinning calibration Top-32 experts/layer (`1,366 MiB`) achieves only **`37.65%`** heldout byte hit rate (`223.28 MB/tok` miss); even Top-128/layer (`5,464 MiB`) misses **`79.78 MB/tok`**.
- **Conclusion:** Further cache-eviction or cache-size tuning on unmodified Qwen4 routing is physically dead. Do not tune cache policies further.

---

## 2. Exact Decode-Token Byte & FLOPs Accounting (`Qwen4-35B-A3B-KLX-IQ1_S.gguf`)

- **Always-active dense weights (40 layers + output head):** `1,777.37 MB` (`1,695.03 MiB`), `4.632 GFLOPs/tok`. Fits inside the `3,072 MiB` VRAM strict cap (`~2.1–2.4 GiB` resident with compute buffers).
- **Routed MoE experts (40 layers × 256 experts, top-8 active):** `11,458.84 MB` (`10,928.00 MiB`) total on disk; **`358.09 MB/tok`** active demand (`2.013 GFLOPs/tok`).
  - Layers 0–23: `1,073,152 B/expert` (`8.59 MB/tok/layer`)
  - Layers 24–31: `1,122,304 B/expert` (`8.98 MB/tok/layer`)
  - Layers 32–39: `1,253,376 B/expert` (`10.03 MB/tok/layer`)
- **Sparse tables on disk (excluded from dense sum):** `per_layer_token_embd.weight` (`5,760.13 MB`, 16 n-gram rows/tok), `token_embd.weight` (`286.06 MB`, 1 row/tok).
- **Excluded from analytical matvec ledger:** KV cache (context-dependent), DeltaNet recurrent states, activation/norm/attention-score FLOPs, OS 4 KiB page-read amplification, vision `mmproj` (`614.19 MB`).
- **RX570 8GB VRAM bandwidth sanity check (analytical):** Total active weights per token = `1,777.37 + 358.09 = 2,135.46 MB/tok`. At RX570 peak VRAM bandwidth (`224 GB/s`, ~`168 GB/s` realistic sustained), even 100% VRAM residency caps decode at `~78.7–104.9 tok/s` for `K=1` without weight/precision reduction or multi-token amortization.

---

## 3. Concrete Breakthrough Design (Two Coupled Axes, Exact Byte Math)

Because `2 GiB RAM + 3 GiB VRAM` leaves at most **`~1.5–2.0 GiB`** for routed experts (after `~1.7 GiB` dense backbone + KV/compute + OS/runtime), hitting **`<= 1 MB/token` SSD reads** requires collapsing the **active expert working set** so `>99.7%` of decode lookups stay resident in `<= 1.5 GiB`:

### Axis 1 (Mandatory for SSD `<= 1 MB/tok`): Locality-Aware Routing / Hot-Tier Expert Collapse
- **Target math:** At `~1.12 MB/expert` (IQ1_S), `1,536 MiB` holds **`~1,438` expert slots** (`~36` experts/layer across 40 layers).
- **To achieve `<= 1.0 MB/tok` SSD miss:** Miss rate must drop from **`36–62%`** (current unregularized Qwen4 routing) to **`<= 0.28%`** (`1.0 / 358.09`).
- **Mechanism (preserving exact `Qwen4-35B-A3B` architecture):**
  1. **Zero-training inference diagnostic (Pilot 1):** Apply a bounded hot-tier router bias / top-M mask (`M ∈ {16, 24, 32, 48}` experts/layer, keeping the rest cold on SSD with gated fallback only when router entropy/margin exceeds threshold `τ`). Measure exact `dev_prompts.jsonl` accuracy vs miss `MB/tok`.
  2. **Router-only + LoRA / lightweight hot-tier distillation (if Pilot 1 shows quality drop):** Freeze the 256 quantized experts (or hot subset), train **only the 40 tiny router matrices (`80 MiB` total!) + optional low-rank adapters** with a locality/capacity-budget loss pushing `>=99.5%` of routing mass onto the `M=32` resident experts/layer while matching full-routing logits (using LAMQ-11.4 or KarLex full-routing logits as local self-distillation teacher, since BF16 teacher is disk/RAM-blocked on this VM).
  3. **Active-k reduction (`top-8 -> top-4` or adaptive `top-k ∈ [2, 8]`):** Cuts active routed-expert demand `2×` (`358 -> 179 MB/tok`) and doubles RX570 VRAM/CPU arithmetic headroom, while keeping exact `Qwen4MoeForConditionalGeneration` weights/architecture.

### Axis 2 (Mandatory for Throughput / RX570 Speed): Packed/Fused Sub-2-Bit Execution + Multi-Token Amortization
- **Measured multi-token coalescing on our 6 T4 MCT1 traces:**
  - `K=1`: `358.09 MB/tok` (`1.000×`)
  - `K=2`: `283.16–299.49 MB/tok` (`0.791–0.836×`)
  - `K=4`: `224.65–242.78 MB/tok` (`0.627–0.678×`)
  - `K=8`: `175.96–186.76 MB/tok` (`0.491–0.522×`)
- **What this proves:** Multi-token speculative verification (exact MTP) or packed/fused 1.5–2.0-bit Vulkan kernels **alone** only give a `~1.5–2.0×` demand reduction (`176–243 MB/tok`), which **cannot** fix the `64–147×` SSD gap. However, **once Axis 1 collapses the hot working set into `<= 1.5 GiB` RAM/VRAM**, Axis 2 (fused IQ1_S/packed Vulkan dequant-GEMV + batch/MTP amortization of the `1,777 MB` dense backbone) is what lifts RX570 decode speed from `3.1 tok/s` toward the `20–60+ tok/s` regime.

---

## 4. Bounded Small Pilot Plan (Fits Current VM: T4 15 GiB, 31 GiB RAM, 40 GiB Free Disk, No Paid Resources)

No multi-day training and no 113 GB BF16 download. Three bounded, falsifiable pilots (~15–45 min total on T4):

1. **Pilot A — Zero-Training Hot-Tier Router Gating Sweep (LAMQ 11.4 or llama.cpp patch, ~15 min):**
   - Select top-`M` experts/layer (`M = 16, 32, 48, 64`) from calibration traces + adaptive cold-expert escape threshold `τ`.
   - Evaluate on `runtime/boom_final/eval/dev_prompts.jsonl` (transparent dev screen) AND record heldout MCT1 traces.
   - **Pass criterion:** Identify the exact Pareto frontier of `(dev_screen_accuracy, resident_MiB, miss_MB_per_tok)`.
2. **Pilot B — Router-Only Locality Self-Distillation on LAMQ 11.4 (T4, ~20–30 min, <4 GiB VRAM overhead):**
   - Only `40 × (2048 × 256) = 20.97M` router parameters (`42 MB` FP16!) are trainable.
   - KL-divergence loss between original LAMQ-11.4 full-routing logits and hot-tier-biased routing logits + L1 mass penalty on cold experts `(e >= M)`.
   - **Pass criterion:** Heldout miss rate drops below `2%` (`<= 7 MB/tok` at `M=32`) with `<= 1/18` dev-screen degradation.
3. **Pilot C — Adaptive `top-k` (`k=4` vs `k=6` vs `k=8`) Sensitivity Screen (~10 min):**
   - Measure `dev_prompts.jsonl` score and active routed bytes/token (`179 / 269 / 358 MB/tok`).
   - **Pass criterion:** Confirm whether `k=4` or confidence-gated `k ∈ {4, 8}` preserves `>=16/18` while halving active expert bytes.

> **Honest physical limit note:** Even with Axis 1 + Axis 2 combined, reaching `100 tok/s` single-stream on RX570 8GB (`224 GB/s`) with `1,777 MB` dense backbone requires **at least `K >= 2` exact multi-token amortization** (or further dense backbone quantization) in addition to `>99.7%` hot-expert residency. If `100 tok/s` on RX570 remains physically unreachable without losing `Qwen4-35B-A3B` quality, the pilots will establish the exact measured Pareto ceiling.
