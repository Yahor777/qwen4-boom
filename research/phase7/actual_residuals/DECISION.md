# Phase 7 — Actual Compression Residuals and Logits-Aware Allocation: DECISION

## Короткий вердикт

**Priority 1 выполнен: frozen Scalar1+rank16 PLE validation даёт NO-GO.** В controlled surrogate все три кандидата проваливают заранее зафиксированные gates `mean domain KLD <= 0.03`, `max domain KLD <= 0.05`. Более того, frozen rank16 adapter ухудшает mean/worst-domain KLD относительно Scalar1.

**Priority 2 выполнен для middle layer 10: actual QMoE residual replay даёт NO-GO для sub-1-bit QMoE как качественно безопасного representation.** Actual unnormalized residual вызывает mean token KLD 0.05755 и mean domain KLD 0.07968 при physical rate 0.90743 bpw. Norm-matched random control имеет почти такой же downstream effect (mean token KLD 0.05467), поэтому actual compression errors не используют заметно менее чувствительные directions.

**Priority 3 частично выполнен:** получена small layer-level downstream KL-per-byte curve для layer 10. При 0.91–2.03 bpw domain-level degradation остаётся высоким; direct symmetric int4 при 4.03 bpw заметно ниже, но это isolated single-layer surrogate и не full-model compression proof. Pairwise simultaneous intervention и late-layer actual residual не запускались: нет position-aligned BF16 weights/Hessians для второго слоя, а полный BF16 checkpoint запрещён.

## Evidence boundary

Все downstream результаты: **MEASURED controlled isolated teacher-forced intervention** в runtime `IQ3_XXS core + exact BF16 PLE`; одновременно это **SURROGATE** относительно полной BF16 модели. Это не integrated codec validation и не autoregressive generation validation. Tesla T4 не является RX570/Polaris evidence.

Direct scalar rate candidates имеют **ANALYTICAL exact packed-bit storage accounting**; их residuals и downstream effects измерены. QMoE physical storage взят из Phase 5 byte-accounted representation.

## Priority 1 — PLE validation

Exact BF16 PLE использовался как reference arm. Scalar quantization выполнялся минимальным runtime hook после concatenated PLE embedding и до key/value projections, без копирования или patch 41GB PLE file. Frozen adapter был hash-verified и применён строго как:

```python
corrected = quantized_embedding + (quantized_embedding @ v) @ u
```

### Gate results

| method | mean domain KLD | max domain KLD | token mean KLD | p90 KLD | delta NLL | PPL ratio | top1 | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Scalar1 | 0.09927 | 0.19687 | 0.08165 | 0.17730 | 0.01234 | 1.01242 | 0.90588 | FAIL |
| Scalar1 + frozen rank16 row | 0.11188 | 0.25298 | 0.09177 | 0.18930 | 0.02175 | 1.02199 | 0.90588 | FAIL |
| Scalar2 | 0.07354 | 0.17376 | 0.05474 | 0.12482 | -0.00248 | 0.99752 | 0.93098 | FAIL |

Worst domains: Russian для Scalar1/adapter (0.19687/0.25298), Polish для Scalar2 (0.17376). Adapter улучшает English/Python/math немного, но ухудшает Russian/Polish/JavaScript и aggregate mean/max domain KLD. Это прямое controlled evidence против использования local reconstruction improvement как достаточного доказательства downstream benefit.

Ограничение: входной corpus содержит семь balanced domain slices, но fixed 512-token chunking оставляет только 31 scored Polish positions из 1275 total. Domain gates усредняют домены равновесно, однако Polish estimate high-variance. Это не отбор по результату; layout унаследован из заранее построенного independent Phase6 corpus.

## Priority 2 — actual QMoE residual replay

Layer 10 actual residual вычислен как:

```text
compressed routed mixture output - uncompressed BF16 routed mixture output
```

на одних и тех же captured controlled-runtime inputs, теми же top8 ids и routing probabilities. Router reconstruction точно совпал с captured ids: top1 agreement 1.0, mean top8 overlap 1.0. Residual не rescale'ился; replay использует eps=1.

Actual residual local error: mean relative L2 **1.04847**, p90 **1.31238**, max **1.56598**. Это соответствует catastrophic local failure Phase5, но теперь измерен downstream effect.

### Zero / actual / norm-matched random

| arm | mean token KLD | mean domain KLD | p90 KLD | delta NLL | PPL ratio | top1 | hidden layer20 mean rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact zero control | 8.69e-07 | ~1e-06 | 1.306e-05 | -2.64e-07 | ~1.0 | 1.00000 | 0.0 |
| actual QMoE residual | 0.05755 | 0.07968 | 0.16155 | 0.02261 | 1.02287 | 0.91137 | 0.24692 |
| norm-matched random | 0.05467 | 0.06980 | 0.14387 | 0.02498 | 1.02530 | 0.92235 | 0.22746 |

Actual/random mean-KLD ratio около **1.05x**. Это не evidence большого direction-specific benefit. По отдельным доменам actual хуже random особенно в Polish (0.20400 vs 0.14867), примерно одинаков в Russian/English/JavaScript и немного лучше в JSON/math выборочно; это не устойчивое преимущество.

BF16-vs-IQ3 reference discrepancy не смешивалась незаметно: offline residual вычислен против BF16 expert reference, а отдельный bounded measurement для top8 most-used experts даёт mean relative L2 примерно **0.268–0.285** между BF16 expert outputs и controlled-runtime IQ3 weight outputs на тех же inputs. Поэтому absolute downstream values являются controlled surrogate values, не BF16 full-model values.

## Router и indexer changes

Diagnostic downstream capture на layer 11 с active routing:

| metric | actual residual vs zero baseline |
|---|---:|
| router top1 changed | 19.375% positions |
| router top8 mean overlap | 0.84028 |
| router top8 p10 overlap | 0.625 |
| router top8 min overlap | 0.25 |
| indexer selected overlap | 1.0 (2545 positions with at least one complete pool) |

Router changes существенны и являются believable mechanism non-smooth downstream response: perturbation layer10 меняет expert selection уже в layer11 почти на каждой пятой позиции.

Indexer overlap=1 измерен по visible pooled blocks после фильтрации invisible padded top-k slots; первые позиции каждой последовательности без complete 4-token pool не имеют rows. Это **не informative long-context result**: model metadata имеет `indexer_top_k=2048`, compress ratio 4, а evaluation context только 512 tokens. В таком окне selection budget фактически exhaustive, поэтому отсутствие изменений ожидаемо и не может объяснять или исключать long-context indexer effects.

## Priority 3 — downstream KL-per-byte screen

Physical bytes указаны для одного layer 10 expert block (256 experts). Direct variants не являются production formats; это diagnostic actual residuals с exact packed-bit accounting payload+fp32 row scales.

| method | bpw | physical bytes | local mean rel-L2 | mean token KLD | mean domain KLD | max domain KLD | top1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| correct QMoE entropy/dictionary | 0.90743 | 91,344,838 | 1.04847 | 0.05755 | 0.07968 | 0.20400 | 0.91137 |
| direct symmetric int1/sign | 1.03125 | 103,809,024 | 0.83789 | 0.05363 | 0.06280 | 0.11644 | 0.92078 |
| direct symmetric int2 | 2.03125 | 204,472,320 | 0.98995 | 0.06425 | 0.07114 | 0.13813 | 0.90667 |
| direct symmetric int4 | 4.03125 | 405,798,912 | 0.21311 | 0.01301 | 0.01543 | 0.02570 | 0.96000 |

Важные выводы:

1. Local relative L2 не монотонно предсказывает downstream KLD: direct int1 имеет меньший local error, чем QMoE, но близкий KLD; direct int2 имеет меньший local error, чем QMoE, но больший mean token KLD.
2. До 2.03 bpw max domain KLD остаётся 0.116–0.204 в этом isolated layer screen. Это далеко от benign degradation.
3. int4 заметно снижает downstream effect, но это не доказательство full-model viability: ошибка в каждом слое может накапливаться, а storage 4 bpw слишком высок для исходного sub-1-bit target.
4. Mean delta NLL иногда отрицателен или мал при заметном KLD/top1 flips; NLL/PPL alone недостаточны.

Pairwise simultaneous intervention не выполнялся: для второго слоя нет actual compression residual с identical-reference inputs и original BF16 weights. Подмена random perturbation sweep была бы именно тем повторением Phase6, которое запрещено.

## GPU budget

Conservative total GPU-related execution, включая initial invalid raw-top-k indexer diagnostic и corrected visible-pool capture: **470.84s = 7.85min** из 15min cap. Peak VRAM downstream/PLE replay **3102MiB**; direct residual export peak **7225.8MiB** на Tesla T4. Это не RX570 performance/compatibility evidence.

## GO / NO-GO

| question | verdict |
|---|---|
| Scalar1 controlled PLE | **NO-GO** |
| Scalar1 + frozen rank16 row adapter | **NO-GO; хуже Scalar1 по mean/max domain KLD** |
| Scalar2 controlled PLE | **NO-GO** |
| sub-1-bit correct QMoE actual residual | **NO-GO как quality-safe compression** |
| local relative L2 как standalone acceptance metric | **NO-GO** |
| downstream KL-per-byte curve | **MEASURED initial single-layer diagnostic** |
| full BF16/full-model claim | **INCONCLUSIVE / unavailable** |
| integrated codec/autoregressive validation | **NOT RUN** |

## Практический вывод

Для исходной цели sub-1-bit expert storage текущие actual compression errors нельзя считать benign: они создают большие domain-sensitive logits changes уже при isolated single-layer teacher-forced replay. Однако downstream response не определяется одним local L2. Любой следующий compression screen должен использовать actual downstream logits/KLD или хотя бы validated sensitivity-weighted objective, а не universal local 5% L2 gate.

