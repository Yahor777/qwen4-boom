# Phase 10 — Decision: Direct Value-Metric Discrete Coding

## Verdict

**NO-GO для масштабирования direct value-metric discrete coding как достаточного решения.**  
**INCONCLUSIVE/BLOCKED для end-to-end model quality**: downstream KLD/PPL не измерялись и не заявляются.

Предустановленный промежуточный gate — минимум **20% heldout functional-error reduction** против equal-byte optimized Scalar1 — **не passed**. Лучший физический equal-byte candidate, product vector codebook `pvq_b8_k256_exact_fullgram`, даёт только:

- validation output mean reduction: **12.20%** (`0.373953` vs `0.425929`);
- majority-unseen validation output mean reduction: **7.41%** (`0.398287` vs `0.430159`);
- truly calibration-unseen unique-row Value relL2 reduction: **5.56%** (`0.569034` vs `0.602506`);
- PR34 independent reduced-precision diagnostic Value relL2 reduction: **7.91%**.

Это больше, чем у binary sign optimization, но недостаточно для gate. Поэтому фаза закрывается без дальнейшего бесконечного scalar/codebook tuning.

## Evidence boundary

| claim | status |
|---|---|
| row/value/output errors на bounded real teacher sequences | **MEASURED** |
| exact physical byte arithmetic | **ANALYTICAL/MEASURED** |
| coordinate-update correctness | **MEASURED brute-force audit** |
| PR34 compact capture comparison | **MEASURED diagnostic**, reduced F16 precision, missing query tensors |
| deployment throughput/memory | **NOT MEASURED** |
| downstream KLD/PPL/perplexity/model quality | **NOT MEASURED** |
| quality GO | **NOT CLAIMED** |

Validation rows не использовались для обучения codebooks, thresholds, selectors или выбора λ. λ=0.1 выбран только по calibration output error. Encoding каждой row выполняется из её собственного original value.

## Experiment 1 — binary sign/scale codeword

Physical layout у binary candidates: **16 sign bytes + 1 scale-index byte = 17 bytes/row**; shared scale metadata 8,256 bytes; nominal total **2,720,069,184 bytes**.

Weighted unique-row results:

| variant | payload | unique Value relL2 | unseen Value relL2 | validation output mean | majority-unseen output mean | interpretation |
|---|---:|---:|---:|---:|---:|---|
| canonical Scalar1 phase9 scale index `A2` | 17 B | 0.602932 | 0.602781 | 0.426275 | 0.430546 | canonical equal-byte baseline |
| Euclidean optimized sign/scale index `B2` | 17 B | 0.602650 | 0.602506 | 0.425929 | 0.430159 | optimized Scalar1 control |
| pure value-metric CD signs + scale index `E` | 17 B | 0.588926 | 0.588923 | **0.438576** | **0.439910** | row Value −2.25%, but full output worsens +2.97% |
| joint value+key λ0.1 discrete `F` | 17 B | 0.590790 | 0.590754 | 0.408125 | 0.408795 | output −4.18%, unseen −4.97% |

Важная диагностика: pure value-metric optimization действительно уменьшает isolated Value metric, но ухудшает key/gate и итоговый post-convolution output. Это не эффект scale quantization: continuous-scale и discrete-scale variants почти совпадают. Значит, ограничение не в одном байте scale.

Coordinate-descent audit:

- analytic flip update против brute-force objective recomputation: max abs error **2.45e-15**, max rel error **1.05e-12** на sampled rows;
- duplicate original row values не дают mismatches;
-winner histogram по deterministic initializations `[33264, 9026, 734]`, поэтому multiple initialization necessary, но это всё ещё local fixed point;
- random-sign initialization требует наибольшего числа flips; результат не является global optimum proof.

## Experiment 2 — metric product vector codebooks

Основной equal-byte candidate `pvq_b8_k256_exact_fullgram`: sixteen width-8 blocks, K=256 entries/block, 16 index bytes + 1 scale-index byte. Scale selection — exact exhaustive search по всем 256 entries под фактическим deployment objective с `BF16(scale*shape)` decode rounding, а не по unrounded continuous product. Shared metadata **1,056,832 bytes**; nominal total **2,721,117,760 bytes = 2.721117760 decimal GB**.

| variant | bytes/row | unique Value relL2 | unseen Value relL2 | validation output mean | majority-unseen output mean |
|---|---:|---:|---:|---:|---|
| Euclidean optimized Scalar1 `B2` | 17 | 0.602650 | 0.602506 | 0.425929 | 0.430159 |
| PVQ block8/K256 exact full-Gram CD | 17 | **0.503352** | **0.569034** | **0.373953** | **0.398287** |
| PVQ block8/K256 block-diagonal control | 17 | 0.509625 | 0.580208 | not propagated | not propagated |
| PVQ block4/K16 exact full-Gram CD | 17 | 0.562997 | 0.574136 | not propagated | not propagated |
| PVQ block8/K64 exact full-Gram CD | 13 | 0.626622 | 0.657201 | not propagated | not propagated |

Ключевые functional comparisons для equal-byte PVQ против `B2`:

- sequence Value relL2: `0.495886` vs `0.566215` (**−12.42%**);
- key relL2: `0.273454` vs `0.418807` (**−34.71%**);
- gate absolute error: `0.002398` vs `0.003071` (**−21.92%**);
- post-convolution output relL2: `0.373953` vs `0.425929` (**−12.20%**);
- majority-unseen output relL2: `0.398287` vs `0.430159` (**−7.41%**);
- worst-domain validation output mean: `0.408345` Russian vs `0.442934` Russian (**−7.81%**).

Это лучший local candidate фазы, но improvement не reaches 20% и заметно weaker на unseen/PR34 independent rows. Разрыв `all_unique` vs `validation_unseen` показывает частичную зависимость от calibration coverage: кодовая книга не переобучена по validation, но хорошо покрывает calibration rows и не даёт соразмерного generalization gain на unseen rows.

PR34 independent reduced-precision diagnostic подтверждает порядок эффекта без использования teacher validation co-occurrence:

- Scalar1 Value relL2: `0.602727`;
- binary metric coding: `0.588300` (**−2.39%**);
- PVQ block8/K256: `0.555049` (**−7.91%**).

PR34 capture нельзя считать full causal validation: exact embedding tensors там уже F16-reduced, query tensors отсутствуют.

Search-depth diagnostic: дополнительное продолжение full-Gram block coordinate descent до6 sweeps меняет truly-unseen Value relL2 только с `0.569034` на `0.568782` (около **0.044%** относительного изменения); на шестом sweep остаётся только24 accepted block changes across20,410 unseen row-head samples. Следовательно, недостаточная глубина search не объясняет failed gate, хотя coordinate descent всё равно остаётся local и не является global optimality proof.

## Experiment 3 — cross-head decomposition и coordination

Exact decomposition validation/calibration показывает, почему per-head objective не переводится в полный выигрыш:

| variant | split | diagonal error energy | cross-term energy | total error energy |
|---|---|---:|---:|---:|
| canonical Scalar1 | calibration | 39.504983 | +6.304619 | 45.809602 |
| binary metric E | calibration | 37.613847 | +7.200072 | 44.813919 |
| canonical Scalar1 | validation | 38.911953 | +5.794269 | 44.706222 |
| binary metric E | validation | 37.082161 | +6.524500 | 43.606661 |

Binary metric optimization снижает diagonal energy примерно на **4.7–4.8%**, но total energy только на **2.2–2.5%**, потому что signed cross-head term становится более positive. Per-head optimization не учитывает cancellation/interference между16 heads.

Calibration-only first-flip complement-orientation oracle:

- candidate rows: 22,614;
- rows with negative exact first-flip delta: **0**;
- negative fraction: **0.0**.

Это не доказывает невозможность любой context coordination, но закрывает простейший shared-row complement mechanism. Любая richer coordination потребовала бы multiple context-dependent variants или extra decoder inputs/bytes; validation co-occurrence использовать запрещено.

## Diagnosis: почему direct metric coding не проходит gate

1. **Не scale bottleneck.** Metric-fitted one-byte scale codebooks имеют small mean scale relative error (~0.0017–0.0019 per head), а continuous/discrete binary variants почти совпадают.
2. **Не ошибка coordinate update.** Exact update audit совпадает с brute-force objective до floating-point noise.
3. **Objective mismatch при pure binary signs.** Оптимизация только \(G_v\) ухудшает key/gate; joint penalty помогает, но даёт лишь около5% output reduction.
4. **Cross-head interactions съедают per-head gain.** Diagonal energy снижается, but total value residual gain меньше из-за positive cross terms.
5. **Code capacity/generalization limitation.** Equal-byte PVQ сильно улучшает calibration-covered rows, но unseen-row gain только5.6–7.9%; lower-rate K64 резко хуже, значит малая codebook capacity не является свободной.
6. **Operator isotropy не объясняет результат.** Value Gram sensitivity реально анизотропна, но finite sign/product codebooks не превращают эту анизотропность в ≥20% heldout functional gain.

## Artifact for optional falsification

`EXACT_CODEC_TEST_VECTORS.npz` содержит 128 deterministic rows (4 calibration + 4 validation-unseen на каждый из16 heads), original BF16 bits, packed codes, scale indices, decoded BF16 reference bits, shared codebooks и Gram blocks. SHA256:

`9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088`


Это достаточно для bitwise runtime decode verification. Учитывая failed 20% gate, full GPU rollout не рекомендуется как следующий шаг по умолчанию. Если Agent4 всё же выполняет cheap controlled falsification, сравнение должно быть exact `pvq_b8_k256` против `B2`/canonical Scalar1 at identical bytes, без retraining и без teacher-dependent inference features.

## Final decision

- **NO-GO**: не масштабировать direct value-metric discrete coding как путь к качественному ≤10GB artifact.
- **INCONCLUSIVE/BLOCKED** для end-to-end quality: downstream KLD/PPL NOT MEASURED, quality GO NOT CLAIMED.
- Рекомендуемое использование результатов: зафиксировать negative boundary и использовать PVQ как diagnostic evidence того, что структура ошибки не сводится к scalar scale или independent per-row sign choice.
