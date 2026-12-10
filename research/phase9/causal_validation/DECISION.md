# Phase 9 — causal validation, reference integrity and shared evidence

## Итоговый вердикт

**Новый decisive causal evidence получен.** Главный результат: catastrophic failure Scalar1/mixed-rate PLE вызван преимущественно corruption **value path**, а не key/gate path. Для expert compression reference-correct direct comparison подтверждает: QMoE остаётся quality-poor, а direct INT4 на selected positions близок к native-IQ3/BF16 replacement gap, но только как high-rate isolated surrogate.

Это не full-BF16 evidence, не integrated deployable codec validation для experts и не RX570 evidence.

## Priority 0 — reference/NLL anomaly

Классификация: **MEASURED**.

Аномалия полностью объяснена:

- все 7 больших NLL anomalies находятся на local position 510;
- target token во всех случаях artificial boundary marker `§`, id `17317`;
- direct FP64 stable-logsumexp NLL: `16.409–30.707`;
- stored-reference NLL обрезан около `16.000–16.273` nats из-за uint16 tail clipping `max_logit - 16`;
- вне boundary positions clipped rows: `0/21` в predetermined audit;
- max C++ vs FP64 NLL diff: `4.71e-05`;
- max stored decode diff: `4.33e-05`;
- full mean ΔNLL exact control: `0.0330237`;
- valid content mean ΔNLL excluding local510: `5.30e-07`;
- excluded positions: ровно 7 scored boundary positions из 1785.

Вывод: reference pipeline корректен для content positions и пригоден для KLD/top1; ΔNLL на boundary artificial targets нельзя интерпретировать как quality degradation. Это не justification для silent removal: positions явно excluded и причина измерена.

Artifacts: `REFERENCE_INTEGRITY.json`, `BOUNDARY_NLL_AUDIT.csv`.

## Priority 1 — correct expert teacher comparison

Классификация: **MEASURED controlled-surrogate isolated teacher-forced intervention**.

Direct paired comparison на 90 predetermined positions, без вычитания KL:

| comparison | mean KL | p90 KL | max KL | top1 |
|---|---:|---:|---:|---:|
| BF16 replacement vs native IQ3 | 0.012525 | 0.031268 | 0.223237 | 0.9556 |
| QMoE vs native IQ3 | 0.041328 | 0.122138 | 0.399360 | 0.9444 |
| direct INT4 vs native IQ3 | 0.019993 | 0.047778 | 0.322148 | 0.9556 |
| QMoE vs BF16 replacement | 0.038245 | 0.114236 | 0.453396 | 0.9556 |
| direct INT4 vs BF16 replacement | 0.012839 | 0.032031 | 0.210659 | 0.9333 |

Интерпретация:

- QMoE не становится приемлемым после correction reference mismatch.
- Direct INT4 имеет mean KL против BF16 replacement почти на уровне native-IQ3/BF16 gap (`0.012839` vs `0.012061`), но это 4.03125 bpw diagnostic, не sub-1-bit candidate и не integrated runtime validation.
- Нельзя называть remaining IQ3 model full BF16 teacher.

Artifacts: `BF16_REPLACEMENT_COMPARISON.csv`, `BF16_REPLACEMENT_SUMMARY.json`.

## Priority 2 — compact reusable capture

Классификация: **MEASURED compact capture**.

Созданы два compact artifacts:

- `compact_capture/layer10_expert_compact_capture.npz` — 3.15 MB;
- `compact_capture/ple_independent_compact_capture.npz` — 5.60 MB.

Внутри есть corrected ordered routing stream `(2560,8)`, normalized routing weights, router margin/entropy stats, compact hidden inputs, native/BF16 mixture outputs, actual residuals, downstream top-logit/entropy/target summaries, PLE row IDs/contexts, exact/quantized embeddings, key/value projections and raw gate dumps.

Дополнительный audit: runtime `ple_rows.csv` содержит 32 leading stale rows от предыдущего/prologue dump, поэтому compact capture использует independently recomputed deterministic n-gram row IDs; recomputation совпала с validated runtime rows на checked positions.

**BLOCKED:** layers 0/20/39 expert captures, individual per-expert output vectors, exact query tensors, position-exact attribution двух extra raw gate values.

## Priority 3 — PLE causal K/V ablations

Классификация: **MEASURED diagnostic oracle**, не deployable format.

| causal arm | mean KL | top1 | interpretation |
|---|---:|---:|---|
| exact K + exact V | `7.07e-08` | 1.000 | control pass |
| quantized K + exact V | `0.018554` | 0.963 | key/gate corruption имеет nonzero но малый effect |
| exact K + quantized V | `0.377164` | 0.843 | почти весь catastrophic effect |
| quantized K + quantized V | `0.376843` | 0.842 | практически совпадает с value-only |

Effect decomposition:

- key-only fraction of joint mean KL: `0.0492`;
- value-only fraction of joint mean KL: `1.00085`;
- additive excess over joint: `0.018876`, то есть interaction есть, но мал относительно value main effect.

Domain tails для value-only corruption: math mean KL `1.201`, English `0.670`, JavaScript `0.283`, Polish `0.243`, Russian `0.119`, JSON/Python около `0.062`. Это evidence сильной domain heterogeneity, но по одному 512-token document на domain нельзя делать общий domain-level вывод.

Internal metrics:

- exact-vs-Scalar1 embedding relative L2 mean `0.600`;
- key projection relative L2 mean `0.420`, cosine mean `0.946`;
- value projection relative L2 mean `0.562`, cosine mean `0.830`;
- gate abs change exact-vs-quantized-key mean `0.003307`, p99 `0.029470`, max `0.501947`; редкие large gate flips существуют.

Downstream layer11 routing changes:

| comparison | top1 changed | mean top8 overlap | mean routing weight L1 |
|---|---:|---:|---:|
| exact vs quantized K only | 5.106% | 0.9586 | 0.07961 |
| exact vs quantized V only | 18.025% | 0.8459 | 0.30310 |
| exact vs quantized K+V | 17.606% | 0.8468 | 0.30156 |

Это независимо подтверждает causal dominance value corruption: value-only damage почти полностью воспроизводит downstream routing disruption joint arm.

Artifacts: `PLE_CAUSAL_ABLATIONS.csv`, `PLE_CAUSAL_SUMMARY.json`, `PLE_INTERNAL_METRICS.csv`, `PLE_GATE_METRICS.json`, `CAUSAL_ROUTER_CHANGES.csv/.npz`.

## Priority 4 — tail error predictability

Классификация: **MEASURED offline oracle evaluation with deployable-only inputs**.

Важное correction после review: первоначальный QMoE tail-prediction split на Phase6 corpus не является независимым document split, потому что несколько domain documents находятся внутри одного 512-token evaluation chunk и training rows могут использовать activations, вычисленные по контексту heldout document. Эти результаты **не используются как evidence**.

Заменяющая проверка использует downstream KLD tails для Scalar1 `quantized_quantized` PLE на Phase8 balanced corpus, где каждый domain является отдельным independently reset 512-token document. Использованы только compressed-runtime-available inputs: RMS quantized embedding, statistics of Scalar1 row scales, RMS quantized key/value projections, local position и current-token boundary indicator. Teacher residuals/logits/future KL не использовались. Split: leave-one-independent-document-out.

Mean across heldout documents, 10% intervention budget:

| method | mean PR-AUC | precision | recall | KL capture |
|---|---:|---:|---:|---:|
| combined logistic deployable features | 0.139 | 0.104 | 0.101 | 0.107 |
| quantized value RMS, train-oriented | 0.148 | 0.115 | 0.220 | 0.142 |
| quantized embedding RMS, train-oriented | 0.137 | 0.099 | 0.072 | 0.124 |
| Scalar1 scale mean, train-oriented | 0.136 | 0.093 | 0.069 | 0.121 |
| random | 0.133 | 0.115 | 0.059 | 0.099 |

При 20% budget quantized value RMS capture `0.236` vs random `0.197`, recall `0.311` vs `0.123`; combined logistic capture `0.189` не лучше random. Сигнал существует только как слабый statistical association и highly unstable across documents.

Вывод: deployable features **не дают validated reliable intervention trigger**. Нельзя использовать activation/value norm или scale statistics как доказанный selective-compression policy. Для expert/QMoE tail prediction с независимыми documents нужен новый genuinely independent corpus и aligned activations; в текущих данных это остаётся unresolved.

Artifacts: `TAIL_PREDICTION.csv`, `TAIL_PREDICTION_SUMMARY.json`.

## Priority 5 — bounded autoregressive generation / RTAQ

Классификация: **MEASURED bounded paired integrated generation diagnostic** для PLE scalar corruption; **BLOCKED** для RTAQ-style expert allocation.

RTAQ methodology из arXiv `2611.37751`: termination-aware quantization выделяет small subset of routed experts, отвечающих за end-of-thinking, и сохраняет их at higher precision. Мы не implement RTAQ expert allocation.

Проведён paired exact-PLE vs Scalar1-PLE generation, deterministic temp0, 32 tokens, 2 prompts:

- capital prompt: outputs identical within bounded prefix, 155/155 chars common;
- arithmetic prompt: exact and Scalar1 diverge after 32 chars; both close `[End thinking]` within 32 tokens;
- exact arithmetic output contains a wrong intermediate/explanatory continuation pattern in this tiny sample, поэтому termination closure само по себе не доказывает correctness.

Вывод: маленький diagnostic не показал catastrophic failure-to-terminate для Scalar1, но sample too small. Это не evidence о long-horizon reasoning и не evidence о QMoE experts.

Artifact: `GENERATION_DIAGNOSTICS.csv`, `GENERATION_OUTPUTS.json`.

## GPU budget

Conservative GPU-related total: **492.372 s = 8.206 min** из cap 900 s. Breakdown в `results/phase9/causal_validation/GPU_ENVIRONMENT.json`. GPU свободен в конце; measurements относятся только к Tesla T4.

## Невыполненное / BLOCKED

- layers 0/20/39 compact capture: нет aligned tensors в рамках budget;
- exact-gate-only и convolution-only oracle controls;
- position-exact attribution двух extra raw gate values;
- multi-document per important domain beyond one 512-token document/domain;
- RTAQ-style termination-aware expert allocation;
- integrated QMoE codec generation;
- full BF16 model validation;
- RX570 performance validation.

## Decision for next research

1. Для PLE compression priority должна быть value reconstruction, а не further key/gate precision allocation.
2. Mixed-rate Scalar1/Scalar2 в текущем виде не имеет смысла повторять; causal evidence says key/gate improvements cannot fix dominant value corruption.
3. Expert compression research should use direct BF16-replacement paired harness as correctness gate before any storage/rate claims.
4. Selective intervention/tail prediction remains unproven; deployable-feature signal exists but is weak and domain-dependent.
5. RTAQ может быть relevant hypothesis for generation termination, но requires expert-level termination identification and independent reasoning benchmarks; текущий diagnostic insufficient.
