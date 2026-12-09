# Phase 8 DECISION — Width-Adaptive MoE functional rank oracle

## Количественный verdict

**NO-GO для uniform width 96–144 на measured routed subset.** Functional rank oracle уже при width144 даёт calibration Eckart–Young lower bound около **0.405** mean на sufficiently slot-represented experts, а validation/test projection errors около **0.545/0.526**. Это на порядок хуже target mean error **0.05**. Поэтому Experiment 1 (channel selection, Nyström, down refit, INT3/INT4 optimization) **не запускался** в соответствии с заранее зафиксированным STOP-gate и прямым указанием не расходовать CPU на очевидно слабый candidate.

**NO-GO нельзя интерпретировать как универсальное математическое доказательство невозможности для всех width-adaptive schemes.** Ограничения: routed activations получены через local GGUF research capture, а не full-BF16 teacher forward; strict independent-document count меньше tested ranks; измерены 16 representative experts из 4 layers, не все 10,240 experts. Поэтому universal claim — **INCONCLUSIVE**, а не impossible.

## Что измерено

- Layers: **0, 10, 20, 39**.
- По каждому layer выбраны 4 expert classes: high-frequency, medium-frequency, low-frequency и additional multilingual/math-coverage expert; всего **16 experts**.
- Canonical capture: full mixed corpus except the final partial chunk, **13,824 token rows**; corpus has 290 source documents/lines total, of which **263 are touched by captured rows**. После conservative exclusion of 27 chunk-start rows split gives **8,974 calibration / 2,417 validation / 2,406 test rows**.
- Split — whole independent source documents/lines using exact tokenizer byte-offset boundaries. Не random positions inside one document.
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
| 64 | 2.102 GB | 8/16 | **0.5823** | 0.6946 | 0.6813 |
| 96 | 3.112 GB | 8/16 | **0.4995** | 0.6270 | 0.6120 |
| 112 | 3.616 GB | 8/16 | **0.4649** | 0.5978 | 0.5813 |
| 128 | 4.121 GB | 8/16 | **0.4336** | 0.5708 | 0.5526 |
| 144 | 4.626 GB | 8/16 | **0.4049** | 0.5448 | 0.5260 |
| 192 | 6.139 GB | 8/16 | **0.3304** | 0.4734 | 0.4534 |
| 256 | 8.158 GB | 8/16 | **0.2502** | 0.3875 | 0.3687 |
| 384 | 12.195 GB | 4/16 | **0.1403** | 0.2250 | 0.2264 |

Interpretation:

1. At the user's target widths 96–144 the oracle lower bound is already **0.40–0.50**, far above 0.05.
2. Even width384 — already too large for the 10GB expert payload in this hypothetical INT4 accounting — leaves mean validation/test projection error about **0.225/0.226**.
3. Therefore the failure is not caused by INT4 quantization or a weak selection heuristic. It is a representational rank bottleneck before quantization.

## High-frequency experts

High-frequency experts are the most important because they carry a large fraction of routed computation. Their width144 errors are uniformly catastrophic:

| layer | expert | calibration slots | oracle width144 | validation projection | test projection |
|---:|---:|---:|---:|---:|---:|
| 0 | 35 | 3057 | 0.3718 | 0.4504 | 0.4446 |
| 10 | 216 | 2594 | 0.4446 | 0.5099 | 0.5583 |
| 20 | 182 | 2059 | 0.4035 | 0.6757 | 0.5854 |
| 39 | 255 | 2409 | 0.4683 | 0.6008 | 0.5831 |
| mean |  |  | **0.4220** | **0.5592** | **0.5428** |

Even at width384, high-frequency mean oracle/validation/test are **0.1359/0.2389/0.2274**. Thus simply reducing high-frequency experts to 96–144 is incompatible with the quality target.

## Sample-count artifact check

The user's warning about sample-count artifacts is confirmed directly. Medium/low-frequency experts often have near-zero calibration oracle error only because `n <= r` or `n` barely exceeds `r`; their independent projection error remains large.

Examples at width144:

| layer | expert | class | calibration slots | calibration oracle | validation projection | test projection |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 60 | low | 35 | ~1e-8 | 0.1988 | 0.4054 |
| 10 | 36 | low | 15 | ~1e-8 | 0.7824 | 0.7977 |
| 10 | 85 | medium | 161 | 0.0946 | 0.7019 | 0.6962 |
| 20 | 204 | medium | 111 | ~2e-8 | 0.6112 | 0.6620 |
| 39 | 127 | low | 23 | ~1e-8 | 0.6300 | 0.7611 |

These near-zero oracle values were not treated as positive evidence.

## Correlation/redundancy diagnostics

For high-frequency experts, mean absolute off-diagonal intermediate activation correlations are small (**0.041–0.057**). Stable ranks are low (**8.16–16.44**) and participation ranks moderate (**40.08–107.28**), but the output spectrum has a long nonzero tail: low effective-rank scalar summaries do not imply low truncation error at width96–144. Channel contribution heterogeneity is substantial (contribution CV about **0.78–1.76**), yet this heterogeneity does not create enough low-rank output compressibility.

Raw spectra and Gram matrices are in:

- `results/phase8/width_adaptive/OUTPUT_SPECTRA.npz`
- `results/phase8/width_adaptive/CHANNEL_GRAM.npz`
- `results/phase8/width_adaptive/EXPERT_SUMMARY.csv`

## Domain coverage

Validation/test projection errors for high and multilingual/math experts at width144 are broad-domain catastrophic rather than isolated to one domain. Mean tokenwise projection error examples: English **0.579**, Russian **0.559**, Polish **0.555**, math **0.562**, Python **0.582**, json_tool **0.615**. JavaScript evaluation remains **BLOCKED**: corpus has only 2 JavaScript documents and test split contains 0 JavaScript rows.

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

The oracle is a necessary lower bound for every possible selection/refit method, including activation magnitude, contribution norm, OMP/greedy covariance selection, GS-MoE/Nyström leverage and least-squares down reconstruction. Since width144 already has lower-bound error about 0.40 on sufficiently represented experts, none of those methods at width144 can reach 0.05 on the same routed distribution. Running them would measure implementation overhead but could not overturn the Eckart–Young bound.

`SELECTED_CHANNELS.npz` therefore deliberately contains only status/metadata and no selected channels. `WIDTH_RATE_DISTORTION.csv` rows are marked `ANALYTICAL_ORACLE_LOWER_BOUND_NOT_DEPLOYABLE`.

## Limitations and evidence labels

- **ANALYTICAL oracle**: Eckart–Young lower bound computed from measured outputs; not a deployable model.
- **MEASURED local computation**: original BF16 expert weights evaluated on captured routed hidden states.
- **SURROGATE activation source**: capture comes from local GGUF research model, not a full original-BF16 teacher forward.
- **BLOCKED positive rank certification**: even full corpus gives at most dozens of independent documents per expert split; `document_count_exceeds_rank_all_splits` is false for all tested rank rows. Positive low-rank evidence would require a corpus with more independent documents per expert than the tested rank.
- **BLOCKED JavaScript domain evaluation**: only two JavaScript documents, no test rows.
- No end-to-end logits/perplexity/generation validation was run.
- No GPU-agent residual export script is provided because there is no promising candidate.

## Final decision

**STOP: width reduction to 96–144 is not a promising path for Qwen4-Boom on this measured routed subset.** The next useful research direction should not be better neuron selection at fixed narrow width; it would need either a different functional decomposition that is not constrained by width-r output rank, substantially wider retained experts incompatible with the target budget, or new evidence that full-BF16 routed activations have much lower rank than the current capture. No such evidence exists in this Phase 8 measurement.
