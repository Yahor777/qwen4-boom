# Phase 8 DECISION — Width-Adaptive MoE functional rank oracle

## Количественный verdict

**NO-GO для uniform width 96–144 на measured routed subset.** Functional rank oracle при width144 даёт calibration Eckart–Young lower bound **0.3354** mean на sufficiently slot-represented experts, а validation/test projection errors **0.5188/0.5078**. Даже самый мягкий из этих показателей более чем в 6 раз хуже target mean error **0.05**. Поэтому Experiment 1 (channel selection, Nyström, down refit, INT3/INT4 optimization) **не запускался** в соответствии с заранее зафиксированным STOP-gate и прямым указанием не расходовать CPU на очевидно слабый candidate.

**NO-GO нельзя интерпретировать как универсальное математическое доказательство невозможности для всех width-adaptive schemes.** Ограничения: routed activations получены через local GGUF research capture, а не full-BF16 teacher forward; strict independent-document count меньше tested ranks; измерены 16 representative experts из 4 layers, не все 10,240 experts. Поэтому universal claim — **INCONCLUSIVE**, а не impossible.

## Что измерено

- Layers: **0, 10, 20, 39**.
- По каждому layer выбраны 4 expert classes: high-frequency, medium-frequency, low-frequency и additional multilingual/math-coverage expert; всего **16 experts**.
- Canonical capture: **13,824 token rows**; corpus has 290 source documents/lines total, of which **263 are touched by captured rows**.
- Contamination-safe filtering: **23 documents / 5,120 rows** crossing chunk boundaries were excluded. Because llama.cpp resets KV context at chunk boundaries, whole chunks were then assigned as indivisible split units. This prevents calibration activations from attending to validation/test documents earlier in the same chunk. Final split: **5,513 calibration / 1,367 validation / 1,823 test rows**, **240 retained documents**.
- Token-to-document boundaries use exact tokenizer byte offsets. Chunk-start rows are conservatively excluded because llama.cpp may replace them with BOS.
- Expert weights — pinned original BF16 HF slices, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Validation/test не использовались для expert selection, covariance/spectrum estimation, projection directions или tuning.

Oracle formula: for calibration routed output matrix \(Y=H D^T\), any width-\(r\) expert has rank at most \(r\); reported tail error is

\[
\sqrt{\frac{\sum_{i>r}\lambda_i}{\sum_i\lambda_i}},
\]

where \(\lambda_i\) are eigenvalues of the output Gram/covariance spectrum. The implementation was unit-tested against direct SVD.

## Main oracle result

`slot-sufficient n` means raw routed slots exceed rank in calibration/validation/test. It does **not** mean strict independent-document sufficiency; see limitation below.

| width \(r\) | hypothetical INT4 projected experts | slot-sufficient experts | oracle calibration mean | validation projection mean | test projection mean |
|---:|---:|---:|---:|---:|---:|
| 64 | 2.102 GB | 7/16 | **0.5187** | 0.6604 | 0.6431 |
| 96 | 3.112 GB | 7/16 | **0.4319** | 0.5957 | 0.5811 |
| 112 | 3.616 GB | 7/16 | **0.3962** | 0.5684 | 0.5548 |
| 128 | 4.121 GB | 7/16 | **0.3643** | 0.5426 | 0.5302 |
| 144 | 4.626 GB | 7/16 | **0.3354** | 0.5188 | 0.5078 |
| 192 | 6.139 GB | 4/16 | **0.2708** | 0.4824 | 0.4741 |
| 256 | 8.158 GB | 4/16 | **0.1918** | 0.4010 | 0.3945 |
| 384 | 12.195 GB | 2/16 | **0.1024** | 0.2332 | 0.2147 |

Interpretation:

1. At the user's target widths 96–144 the oracle lower bound is **0.335–0.432**, far above 0.05.
2. Even width384 — already too large for the 10GB expert payload in this hypothetical INT4 accounting — leaves mean validation/test projection error about **0.233/0.215**.
3. Therefore the failure is not caused by INT4 quantization or a weak selection heuristic. It is a representational rank bottleneck before quantization.

## High-frequency experts

High-frequency experts are the most important because they carry a large fraction of routed computation. Their width144 errors are consistently large:

| layer | expert | calibration slots | oracle width144 | validation projection | test projection |
|---:|---:|---:|---:|---:|---:|
| 0 | 35 | 1174 | 0.3065 | 0.4781 | 0.4747 |
| 10 | 216 | 1433 | 0.4219 | 0.5774 | 0.5271 |
| 20 | 26 | 1295 | 0.3726 | 0.4311 | 0.5059 |
| 39 | 45 | 1150 | 0.1630 | 0.2323 | 0.2461 |
| mean |  |  | **0.3160** | **0.4297** | **0.4385** |

Even at width384, high-frequency mean oracle/validation/test are **0.0873/0.1840/0.1861**. One layer39 high-frequency expert is closer to low-rank structure, but the class mean remains above the quality target and width384 is already over budget.

## Sample-count artifact check

The user's warning about sample-count artifacts is confirmed directly. Medium/low-frequency experts often have near-zero calibration oracle error only because `n <= r` or `n` barely exceeds `r`; their independent projection error remains large.

Examples at width144:

| layer | expert | class | calibration slots | calibration oracle | validation projection | test projection |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 95 | medium | 145 | 0.00045 | 0.4560 | 0.4662 |
| 0 | 239 | low | 23 | ~1e-8 | 0.7673 | 0.3137 |
| 10 | 224 | medium | 101 | ~1e-8 | 0.6978 | 0.5883 |
| 10 | 129 | low | 10 | ~1e-8 | 0.7868 | 0.8217 |
| 20 | 138 | medium | 85 | ~1e-8 | 0.7066 | 0.7966 |
| 39 | 73 | medium | 119 | ~2e-8 | 0.7600 | 0.7180 |

These near-zero oracle values were not treated as positive evidence.

## Correlation/redundancy diagnostics

For high-frequency experts, mean absolute off-diagonal intermediate activation correlations are **0.046–0.139**. Stable ranks are **3.11–9.55** and participation ranks **7.71–43.76**, but the output spectrum has a long nonzero tail: low effective-rank scalar summaries do not imply low truncation error at width96–144. Channel contribution heterogeneity is substantial (contribution CV about **1.58–2.22**), yet this heterogeneity does not create enough low-rank output compressibility.

Raw spectra and Gram matrices are in:

- `results/phase8/width_adaptive/OUTPUT_SPECTRA.npz`
- `results/phase8/width_adaptive/CHANNEL_GRAM.npz`
- `results/phase8/width_adaptive/EXPERT_SUMMARY.csv`

## Domain coverage

Validation/test projection errors for high and multilingual/math experts at width144 are broad-domain catastrophic rather than isolated to one domain. Mean tokenwise projection error examples: English **0.562**, Russian **0.554**, Polish **0.574**, math **0.502**, Python **0.457**, json_tool **0.546**. JavaScript remains **BLOCKED**: after contamination-safe filtering only 12 JavaScript rows remain, all in test, from one small document; the long JavaScript document crosses chunk boundaries and is excluded.

## Physical accounting

User reference formula reproduced exactly:

`bytes/expert(width)=3*2048*width/2 + 4*(2*width+2048)` for INT4 plus FP32 per-output-row scales.

| width | bytes/expert | projected 40x256 experts |
|---:|---:|---:|
| 96 | 303,872 | 3,111,649,280 bytes = 3.112 GB |
| 112 | 353,152 | 3,616,276,480 bytes = 3.616 GB |
| 128 | 402,432 | 4,120,903,680 bytes = 4.121 GB |
| 144 | 451,712 | 4,625,530,880 bytes = 4.626 GB |
| 256 | 796,672 | 8,157,921,280 bytes = 8.158 GB |
| 384 | 1,190,912 | 12,194,938,880 bytes = 12.195 GB |

These are hypothetical reference layouts only. Container index, channel-selection metadata, alignment beyond nibble packing and non-expert tensors are not included. No deployable candidate is claimed.

## Why Experiment 1 was not run

The oracle is a necessary lower bound for every possible selection/refit method, including activation magnitude, contribution norm, OMP/greedy covariance selection, GS-MoE/Nyström leverage and least-squares down reconstruction. Since width144 already has lower-bound error about 0.335 on sufficiently represented experts, none of those methods at width144 can reach 0.05 on the same routed distribution. Running them would measure implementation overhead but could not overturn the Eckart–Young bound.

`SELECTED_CHANNELS.npz` therefore deliberately contains only status/metadata and no selected channels. `WIDTH_RATE_DISTORTION.csv` rows are marked `ANALYTICAL_ORACLE_LOWER_BOUND_NOT_DEPLOYABLE`.

## Limitations and evidence labels

- **ANALYTICAL oracle**: Eckart–Young lower bound computed from measured outputs; not a deployable model.
- **MEASURED local computation**: original BF16 expert weights evaluated on captured routed hidden states.
- **SURROGATE activation source**: capture comes from local GGUF research model, not a full original-BF16 teacher forward.
- **BLOCKED positive rank certification**: even after the full-corpus capture, `document_count_exceeds_rank_all_splits` is false for all tested rank rows. Positive low-rank evidence would require more independent documents per expert split than the tested rank.
- **BLOCKED JavaScript domain evaluation**: contamination-safe filtering leaves only 12 JavaScript rows from one document and no calibration/validation coverage.
- No end-to-end logits/perplexity/generation validation was run.
- No GPU-agent residual export script is provided because there is no promising candidate.

## Final decision

**STOP: uniform width reduction to 96–144 is not a promising path for Qwen4-Boom on this measured routed subset.** The next useful research direction should not be better neuron selection at fixed narrow width; it would need either a different functional decomposition that is not constrained by width-r output rank, substantially wider retained experts incompatible with the target budget, or new evidence that full-BF16 routed activations have much lower rank than the current capture. No such evidence exists in this Phase 8 measurement.
