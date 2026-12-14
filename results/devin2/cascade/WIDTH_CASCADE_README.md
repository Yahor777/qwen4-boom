# H8: Downstream cascade validation of progressive width — PILOT

Scope: emulation of k-width channel truncation injected into **real BF16 forward** via a ggml
tensor-callback that mutates the `ffn_moe_swiglu` output in-place at the target layer(s)
(zeroing non-selected channels per token per expert, selection = `|silu(gate)|·‖wd_col‖`,
exactly the H7 progressive-revelation rule). Validation split only, paired against exact
BF16 baseline logits with `llama-perplexity --kl-divergence` (covariance-corrected CIs).

Full machine-readable results: `WIDTH_CASCADE_VALIDATION.json` (includes token counts,
val split IDs, per-chunk CIs, runtime/model hashes, threshold rationale).

## Headline results (final chunk, tightest CI; 2047 scored tokens, val docs 001/007/011)

| config | ln(PPL ratio) | KLD | same-top |
|---|---|---|---|
| k384-gonly L10 | +0.0004 ± 0.0039 | 0.0055 | 96.0% |
| k320-gonly L10 | −0.0028 ± 0.0043 | 0.0061 | 96.4% |
| k256-gonly L10 | +0.0007 ± 0.0057 | 0.0086 | 95.7% |
| **k320-random L10 (neg ctrl)** | +0.0045 ± 0.0070 | **0.0143** | 94.7% |
| k320-gonly L0 | +0.0096 ± 0.0050 | 0.0098 | 95.3% |
| k320-gonly L20 | +0.0097 ± 0.0048 | 0.0070 | 96.0% |
| k320-gonly L39 | +0.0034 ± 0.0033 | 0.0038 | 95.8% |
| **k320-gonly multi L0+10+20+39** | +0.0067 ± 0.0066 | 0.0173 | 92.8% |

## Findings

1. **Selection mechanism validated downstream**: importance-selected k320 produces 2.3× less
   KLD than random selection at identical bytes/k — the H7 selection rule carries real signal
   into downstream behavior, not just local mixture error.
2. **PPL impact at k320/k384 single-layer L10 is statistically zero** (paired CI ±0.4–0.6%);
   degradation concentrated in early chunks (short-context positions).
3. **Layer heterogeneity is real**: L0/L20-only injection gives significant ~+1% PPL degradation
   while L10/L39 are neutral — layer choice matters as much as k.
4. **Multi-layer cascade is sub-additive in KLD** (multi 0.017 < sum of singles 0.027) but real:
   +0.7–1.3% PPL at k320 on only 4 of 40 layers. Extrapolating width truncation to all 40 layers
   is NOT justified by this pilot without further measurement — recommend k384 default or
   layer-selective application, and measure before any all-layer integration.
5. q3_K downstream noise control NOT measured (cost: per-layer quantized GGUF conversion);
   see JSON `controls` for the local-error calibration argument. Verdict: **PASS_WITH_CAVEATS**
   under the explicitly stated thresholds in the JSON — decision on the quality/traffic
   tradeoff belongs to integration.

## Reproduce

```
cd /home/ubuntu/repos/llama.cpp && git apply <width_hook.patch>   # then rebuild llama-perplexity
QWEN_WIDTH_K=320 QWEN_WIDTH_LAYERS=10 QWEN_WIDTH_MODE=gonly QWEN_WIDTH_WDN=<wdnorms dir> \
  llama-perplexity -m <BF16 gguf> -f val3.txt --ctx-size 512 -b 512 \
  --kl-divergence --kl-divergence-base base_logits.bin
```
