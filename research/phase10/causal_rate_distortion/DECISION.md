# Phase 10 — causal rate-distortion and speculative acceptance: DECISION

## Вердикт

**Центральный measured result:** в controlled surrogate (`IQ3_XXS core + exact BF16 PLE reference`, fixed quantized K) oracle Value recovery должен убрать почти весь Scalar1 Value residual. Минимальная измеренная точка сетки, проходящая оба screening gates, — **alpha = 0.9375**: только **6.25%** исходного residual остаётся в oracle intervention. Точка **alpha = 0.875** уже проходит mean-domain gate, но не проходит worst-domain gate (English mean KLD `0.051644 > 0.05`). Это не fraction of weights, не bits и не deployable compression ratio.

**Практический вывод для compression program:** частичное улучшение Value coding на 10–50% недостаточно. Нужен почти точный Value path либо fundamentally другое представление. Это не ещё одно подтверждение, что Scalar1 плохой; это количественная rate-distortion граница для recovery.

## Priority 1 — measured Value recovery response

Все значения ниже — **MEASURED** на Phase8 balanced corpus, 1785 scored positions, artificial boundary target `§` исключён только из corrected content NLL. K — fixed quantized. `alpha` — linear oracle interpolation `Vq + alpha*(Vexact-Vq)` до linear value projection.

| alpha | mean KLD | worst-domain mean KLD | p90 token KLD | top1 | corrected content mean ΔNLL |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.376843 | 1.202737 | 0.997688 | 0.842017 | 0.238754 |
| 0.25 | 0.240312 | 0.746890 | 0.580851 | 0.883473 | 0.144700 |
| 0.5 | 0.108508 | 0.289715 | 0.207344 | 0.921008 | 0.051388 |
| 0.75 | 0.045147 | 0.098118 | 0.084553 | 0.953501 | 0.011633 |
| 0.875* | 0.027631 | 0.051644 | 0.055278 | 0.961905 | 0.005484 |
| 0.9375* | 0.021608 | 0.031862 | 0.045389 | 0.963585 | 0.000691 |
| 1 | 0.018554 | 0.034756 | 0.041628 | 0.963025 | -0.007824 |

`*` — post-registered refinement points, добавленные до их GPU execution после исходной сетки; они не меняли gates.

Gate interpretation:

- mean-domain gate `<=0.03`: alpha `0.875` уже проходит (`0.027631`);
- worst-domain gate `<=0.05`: alpha `0.875` не проходит из-за English `0.051644`;
- minimum measured grid point passing both gates: **alpha `0.9375`** (`mean=0.021608`, worst=`0.031862`);
- alpha `1` тоже проходит, но curve не является строго monotone по всем доменам: English при alpha=1 (`0.034756`) немного выше, чем при alpha=0.9375 (`0.031862`). Поэтому нельзя утверждать monotone threshold для всех промежуточных alpha. Консервативная инженерная цель — near-complete Value residual removal, а не «93.75% достаточно всегда».

Downstream layer11 router changes на исходной pre-registered сетке, exact-ID-aligned:

| alpha | top1 changed | mean top8 overlap | mean routing weight L1 |
|---:|---:|---:|---:|
| 0 | 17.606% | 0.846784 | 0.301560 |
| 0.25 | 13.867% | 0.884312 | 0.227074 |
| 0.5 | 9.794% | 0.913749 | 0.166764 |
| 0.75 | 6.027% | 0.943813 | 0.108566 |
| 1 | 5.106% | 0.958566 | 0.079613 |

Quadratic comparison: endpoint-conditioned quadratic model для ALL mean KLD предсказывает crossing mean gate около alpha `0.821267` и отклоняется от measured interior points максимум примерно на 14.4% relative в проверенной сетке. Но это только **ANALYTICAL interpolation**: она не описывает worst-domain nonmonotonicity и не используется как proof.

## Priority 2 — Value error direction

Diagnostic ниже выполнен в **PLE embedding-input space**, где Scalar1 codec фактически работает; после linear value projection эти directions не являются orthonormal output-space PCA. Поэтому результат отвечает на вопрос о compressible input-error directions, а не о полной output-space eigenspectrum.

Directions построены из frozen random PLE-table row sample (768 rows/head, seed 20261210), не из evaluation documents и не из одних и тех же documents fit/eval. Top32 directions объясняют только около **39.7%** random-table Scalar1 residual variance. Поэтому само предположение о малом dominant subspace уже слабое.

Measured downstream mean KLD:

| intervention | mean KLD | worst-domain mean KLD | interpretation |
|---|---:|---:|---|
| actual full residual | 0.018554 | 0.034756 | correct oracle residual, fixed quantized K |
| random norm-matched | 0.517351 | 1.480324 | random wrong direction хуже Scalar1 baseline |
| dominant32 norm-matched | 0.358810 | 1.190361 | direction specificity есть, но dominant-only недостаточно |
| remaining96 norm-matched | 0.144511 | 0.448036 | complement ближе к реальному residual и значительно лучше dominant-only |
| dominant32 raw projection | 0.309361 | 0.943229 | raw projection без renormalization всё ещё catastrophic |
| remaining96 raw projection | 0.133153 | 0.407885 | raw complement лучше, но далеко от gates |

Вывод: **Value error нельзя считать low-dimensional в top32 calibrated directions**. Direction specificity существует (random намного хуже structured residual components), но важная информация распределена по high-dimensional complement. Codeword/projection design, защищающий только несколько dominant directions, не имеет обоснованного шанса достичь alpha~0.94 equivalence.

Важное ограничение: balanced corpus содержит один independently reset document на domain, поэтому exact crossing alpha имеет small-sample uncertainty и не является universal constant. Дополнительное ограничение: norm-matched arms нормализуют component до full residual norm и поэтому измеряют direction, а не deployable magnitude; raw projection arms сохраняют natural magnitude. Calibration является uniform table-row calibration, не activation-frequency weighted; это нестандартный diagnostic, но он не использует evaluation documents для fit.

## Priority 3 — DFlash2 acceptance

**BLOCKED before GPU execution.** Нет валидной paired acceptance measurement.

Точные причины:

1. Published BF16 draft checkpoint имеет exact size `790326352` bytes и `has_embed_tokens=false`; embedding/output head отсутствуют, а README требует target model. Conversion path ожидает target HF Safetensors. Полный BF16 target download запрещён, а reconstructing these tensors из compressed GGUF был бы unvalidated semantic substitution.
2. Local qwen4exp runtime не воспроизводит Qwen4 DFlash2 mixed-attention hidden-tap capture из upstream PR33695; существующий механизм capture использует hc stream mean. Корректный backport требует изменения representation layer-input enum/context/graph/speculative wiring и validation exact taps.
3. External pooled AL `4.354` на GB300/NVFP4/long-context serving не evidence для compressed surrogate, T4 или RX570.

См. `DFLASH_BLOCKED.md`. GPU time spent on DFlash: **0 s**.

## Priority 4 — new CPU candidates

GPU evaluation новых candidates **не выполнялась**, потому что ни один не прошёл screening prerequisites:

- PR36 functional mixture dictionary: даже non-deployable per-token NNLS oracle на layer10 при budget-feasible k около 123–125 имеет mean relL2 около `0.188–0.191` и p90 около `0.557–0.566`; STOP gate failed до quantization. Deployable router может быть только хуже.
- PR35 compact mixed6 exact storage `2894923104` bytes, но local validation mean output relL2 `0.370924` против Scalar1 `0.426284`: только около **13.0%** error reduction, далеко от measured Value recovery requirement. Повторный GPU sweep запрещён и не оправдан.
- Agent3 value-metric codewords на audit cutoff не найдены как опубликованный artifact с exact bytes, encoded/projected outputs и heldout CPU evidence.

См. `CANDIDATE_COMPARISON.csv`.

## Priority 5 — compact shared data

Existing Phase9 compact captures и Phase8 reference were sufficient; no additional capture was needed. Compact artifacts remain analysis copies, not exact FP32/BF16 full references.


## GPU budget

Actual cumulative GPU-related wall: **526.508 s = 8.775 min** из cap **900 s** (remaining 373.492 s).

- alpha perplexity/refinement: 124.696 s;
- alpha downstream router captures: 137.491 s;
- corrected direction diagnostics: 124.978 s;
- superseded first direction implementation: 139.344 s;
- DFlash: 0 s;
- new candidates: 0 s;
- failed GPU launches: 0;
- peak observed VRAM: 3188 MiB на Tesla T4;
- GPU processes after completion: none observed.


Accounting note: первый direction batch использовал BF16 rounding после oracle correction и был заменён corrected unrounded rerun. Его GPU wall не используется как evidence, но включён в cumulative accounting выше.

Tesla T4 — research-only evidence, **не RX570 evidence**.

## Final interpretation

1. Value path остаётся dominant causal bottleneck, но теперь есть quantitative recovery curve.
2. Partial improvement недостаточно: even 87.5% oracle residual removal fails worst-domain gate narrowly; 93.75% passes on measured grid.
3. Value error high-dimensional; dominant-only low-rank/directional protection не выглядит перспективным.
4. DFlash acceptance пока нельзя использовать как execution escape hatch: нет compatible artifact/runtime pair.
5. Production runtime по-прежнему не обоснован. Следующий полезный шаг — не строить engine, а проверить, может ли вообще CPU-side codec достичь near-complete Value functional error reduction при physical-byte constraints.
