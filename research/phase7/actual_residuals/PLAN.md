# Phase 7 — Actual Compression Residuals and Logits-Aware Allocation

## Статус

План зафиксирован до получения результатов Phase 7. Это исследовательский bounded screen, не production runtime и не доказательство полной BF16 модели.

## Источники

- PR #17: correct QMoE baseline и провал routed mixture quality.
- PR #19/#22: frozen rank16 PLE adapter `embed_lowrank16_row`.
- PR #21: controlled downstream sensitivity harness и independent Phase 6 test split.
- PR #23: entropy-constrained expert coding evidence; local coding остаётся catastrophic на tested bounded candidates.

Frozen adapter artifact copied read-only from PR #22 commit `70633f56c0c89be24af7b372e1140cda4a2c591e`:

- `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
- SHA256 `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`

## Controlled surrogate

Runtime: existing IQ3_XXS core plus exact BF16 PLE unless an arm explicitly quantizes/corrects the gathered PLE embedding. Это MEASURED controlled surrogate, но SURROGATE относительно full BF16 teacher. Tesla T4 не является RX570 evidence.

## Priority 1 — PLE validation

Arms без отбора по результату:

1. exact BF16 PLE baseline;
2. Scalar1 deployment embedding;
3. Scalar1 + frozen `embed_lowrank16_row` correction;
4. Scalar2 deployment embedding.

Correction formula before key/value projections:

```text
corrected = quantized_embedding + (quantized_embedding @ v) @ u
v: (2048,16), u: (16,2048)
```

Runtime hook applies scalar row quantization to each 128-dimensional PLE row before concatenation semantics are consumed by key/value projection. No full-table copy and no GGUF patching. Therefore no re-quantization artifact is introduced after correction.

Evaluation: same independent Phase 6 test corpus, same tokenization/chunking/reference methodology as Phase 6, balanced seven domains. Metrics per domain and ALL: mean/p90/max KLD, mean ΔNLL, PPL ratio, top1 agreement.

Pre-registered gate:

- mean domain KLD ≤ 0.03;
- max domain KLD ≤ 0.05.

Interpretation gate:

- PASS только если both criteria met;
- FAIL если either criterion missed;
- BLOCKED если runtime hook or correct reference cannot be implemented/verified.

Positive control: zero correction/no-op must be exact or within previously measured quantized base-logit noise floor.

## Priority 2 — actual compression residual replay

Use existing real routed activations and BF16 expert weight slices where available. Actual residual means:

```text
compressed_expert_output(inputs) - uncompressed_reference_expert_output(inputs)
```

on identical inputs and identical routing positions. Primary replay uses unnormalized actual residuals. Compare:

1. exact zero control;
2. actual residual;
3. norm-matched random control.

Initial informative screen targets layer 10 (middle) and, only if budget allows, one late layer. Routing/indexer remain active. Frozen routing is only a labelled diagnostic, not the main quality arm.

Required auxiliary evidence:

- router top8 overlap/changes;
- indexer/selected token overlap where applicable;
- exact residual scale and position alignment manifest;
- explicit BF16-vs-IQ3 reference separation. If BF16-vs-IQ3 discrepancy cannot be measured, result remains controlled surrogate rather than BF16 proof.

## Priority 3 — rate-distortion/interactions

Only if the 15 minute initial GPU-related execution budget remains after Priorities 1 and 2:

- compare available actual byte-rate candidates at matched positions;
- emit downstream KL-per-byte rows;
- optionally run one pairwise simultaneous intervention between two layers.

No generic random magnitude sweep repetition.

## GPU budget

Maximum initial GPU-related execution: 15 minutes. CPU preparation, compilation and analysis are separate. GPU wall time is recorded per process and aggregated conservatively. No scaling beyond bounded screen without evidence.

## Deliverables

- `LAYER_RATE_DISTORTION.csv`
- `TOKENWISE_LOGITS_QUALITY.csv`
- `ROUTER_CHANGES.npz` if routing capture is implemented
- `INDEXER_CHANGES.csv` if indexer capture is implemented/applicable
- `RESIDUAL_MANIFEST.json`
- `PLE_VALIDATION.csv`
- `GPU_ENVIRONMENT.json`
- `DATA_AUDIT.json`
- `REPRODUCE.md`
- `DECISION.md`

Large tensors are not committed. Compact manifests, CSVs and deterministic reproduction commands are committed.

## Forbidden

- no full BF16 checkpoint download;
- no validation/test use for training/tuning;
- no main modification or merge;
- no expert deletion;
- no claiming subset success as full-model success;
- no representing T4 measurements as RX570 evidence;
- no treating isolated replay as integrated codec/autoregressive generation validation.
