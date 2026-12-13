# Devin2 append 2026-12-13 — owner directive: quality-preserving speed opportunities + regression harness

## Exact owner prompt (abridged reference)
"Deliver practical same-checkpoint quality-preserving speed opportunities: inspect actual tensor census and route traces, identify reversible packing/layout or lossless compute skips (not assumed savings)... If genuinely new resource-feasible candidate exists, implement actual packed artifact... otherwise deliver a bounded quality regression harness for coordinator's new runtime (matched logits, greedy, RU/PL/EN/code/math, vision later)."

## Results

### 1. Tensor census + lossless audit — TENSOR_CENSUS_LOSSLESS_AUDIT.json sha256 10c8facc430911f39a088a04c568a47d42ec25c0dfe5f1cfa25cdff4f5cf139d
- Census of real hybrid artifact: routed experts Q3_K 13.84GB (72%), PLE packed I8 3.23GB (16%), output Q5_K 0.35GB, attention 0.81GB, ssm 0.22GB.
- Lossless entropy coding measured DEAD on real tensor bytes (zlib-9/lzma-6, 4MB samples): ratios 0.98-1.00 everywhere; best 2% on token_embd (5.7MB), 1% PLE (32MB). Quantized tensors are entropy-saturated.
- No reversible packing/layout or lossless compute skip exists beyond what the design already implements (topk routing, sparse attention, fused gate_up, I8 PLE). Weight tying is lossy not reversible.
- Speed arithmetic stands: SSD miss floor ~49MB/forward vs 14MB/output budget = 28.6 tok/s lossless ceiling; quality-preserving levers exhausted at byte level.

### 2. Quality regression harness — results/devin2/quality_regression/
- HARNESS_MANIFEST.json sha256 cf700abce3200e95e804c556349fbbc2573a1a25d8cf5801e9b704aa3fb3eb9d
- Usage: `run_regression.sh MODEL.gguf OUTDIR [BINARY]` — parallel 6-domain teacher-forced KLD vs pinned BF16 reference logits, outputs machine-readable REGRESSION_RESULT.json.
- Domains (independent val split): english doc001, json_tool doc007, math doc011, polish doc017, python_code doc023, russian doc029.
- Baseline current candidate (validated logs, same protocol): english 0.4262, polish 0.3593, math 0.0263, json_tool 0.0104, python_code/russian in baseline_hybrid/REGRESSION_RESULT.json. Natural-language tails dominate — consistent with all prior findings.
- Binary requirement: patched integration runtime llama-perplexity (build-rt); stock build-cpu cannot load hybrid layout.
- Vision harness: not included (marked limitation).

No new resource-feasible candidate exists; no training run; fallback untouched.

## 2026-12-13 expert low-bit downstream lane (coordinator prompt 16:36/16:39 UTC+1)

Exact prompt: tensorwise routed-expert low-bit sensitivity matrix (all-q2_K, asymmetric gate_up/down q2/q3, IQ2_XXS boundary, IQ1 if tooling faithful), staged effort: captured-state screen first, downstream only for all-q2 reference + best asymmetric + IQ1 if not catastrophic; exact byte accounting and hashes mandatory; no runtime integration.

Results: BOTH downstream arms CATASTROPHIC. all_q2_K mean KLD 0.4767 (delta +0.2754 vs production 0.2013); guq2_dnq3 mean 0.3696 (+0.1683). Polish/english/russian dominate damage. Captured-state screen (BF16 originals, layer0): down-projection more sensitive than gate_up; iq2_xxs dominated by plain q2_K even with genuine imatrix; iq1_s catastrophic locally (0.330, 10x production); iq1_m absent from ggml build (exact tooling gap). FINAL VERDICT: routed-expert low-bit path closed downstream — degradation catastrophic not graceful at every q2-range point; IQ1-range byte arithmetic (only path approaching 14MB/token) unreachable quality-wise. Artifacts: EXPERT_LOWBIT_DOWNSTREAM.json sha256 49a6725151292abadfb8e8198bb5c7a6c7de4e1f7f992e5b31d6a6ab093dd411, EXPERT_LOWBIT_CAPTURED_SCREEN.json sha256 76944fc7475b4e60ade10c8cf1802bc968727ea0d90a83a3df2adc1561698ad3. Diag gguf sha256: allq2 87cca1d2a3d44ae0e5df97814f6be1e04886089eff971018f9f5e5527087a4e4, guq2dnq3 80eb573ecb1059358ab761c968e8b26ab9c88f34e1c8ab96936065938acac490 (deleted post-hash, bit-reproducible).
