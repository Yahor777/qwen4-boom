# Phase 2D — permutation-aware redundancy экспертов

## Verdict

**NO-GO для проверенной permutation/reciprocal-scaling гипотезы в измеренной выборке.** В 12,288 sampled BF16 нейронах не найдено ни одного допустимого совпадения с совместной перестановкой `gate/up` rows и `down` columns и reciprocal scaling `up/down` в tolerance 5%. Поэтому физическое хранение с перестановками не даёт сжатия уже до вопроса о качестве: **0.9979x** от original BF16 size; закодированный сэмпл на **0.2116% больше** исходного из-за служебных индексов.

**INCONCLUSIVE для полного checkpoint:** измерены только 24 из 10,240 экспертов основных слоёв (0.234%), хотя выборка стратифицирована по 4 глубинам и routing-frequency strata. Это не доказательство невозможности для всех экспертов и не исключает другой механизм избыточности.

## Что именно проверялось

Для нейрона \(j\) эксперта SwiGLU был разложен как

\[
y_j(x)=d_j\,\mathrm{silu}(g_j^\top x)\,(u_j^\top x),
\]

где `gate` и `up` — первая и вторая половины fused `gate_up_proj` (`chunk(2, dim=-1)` в HF implementation), а \(d_j\) — column `down_proj`, транспонированный в строку нейрона.

Проверенные инварианты:

1. совместная перестановка `gate` row, `up` row и `down` column;
2. reciprocal scaling \(u'_j=c\,u_j\), \(d'_j=d_j/c\), включая отрицательный \(c\), если знаки up/down cosines согласованы;
3. совпадение neuron-level function signatures по cosine similarity;
4. shared neuron blocks между experts внутри слоя и между слоями;
5. cross-layer структурное сходство.

**Произвольные rotations не использовались и не предполагались сохраняющими функцию.**

## Данные и выборка

Checkpoint: `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.

CPU-only HTTP range reads загрузили полные матрицы только выбранных экспертов: **150,994,944 bytes = 144 MiB = 0.140625 GiB**, около **0.133%** полного tensor payload checkpoint. Полный checkpoint не скачивался и целиком в RAM не загружался.

Выбрано 6 экспертов на слой по calibration routing frequency: top-2, median, lowest nonzero, unused (или random/fill), deterministic random.

| layer | experts (`id`: routing count, reason) |
|---:|---|
| 0 | 60:742 top1; 209:418 top2; 210:31 median; 4:1 low; 6:0 unused; 104:81 random |
| 10 | 235:1122 top1; 170:968 top2; 62:12 median; 18:1 low; 2:0 unused; 220:134 random |
| 20 | 209:1531 top1; 27:968 top2; 215:8 median; 8:1 low; 4:0 unused; 253:0 random |
| 39 | 94:833 top1; 30:540 top2; 24:16 median; 7:1 low; 0:0 unused; 101:0 random |

Всего: 24 эксперта × 512 нейронов = **12,288 neurons**.

## Validation design

- Input/output координаты были разделены на непересекающиеся train/heldout половины по 1024 dimensions.
- Screening использовал random projections только train-half signatures; candidates затем точно проверялись без projection на train и heldout координатах.
- Match score: `min(cos(gate), abs(cos(up)), abs(cos(down)))`; знак `gate` не удаляется, потому что sign flip gate не является инвариантом для SiLU.
- Reciprocal scale estimation выполнялась на train half; `abs(c_up*c_down - 1)` должен быть ≤0.05.
- Candidate screen threshold: 0.30. Независимый random negative control имел max screen score 0.1749, поэтому threshold не находится в хвосте random noise.
- Function-space validation: independent heldout standard-normal synthetic hidden states — 32 samples для per-neuron replacement candidates и 64 samples для whole-expert reconstruction. Это function-space test, но **не измерение на реальных activations модели**.

## Controls

| control | результат |
|---|---|
| synthetic positive | 64/64 внедрённых permuted+reciprocally-scaled нейронов восстановлено; recall **1.0**, precision **1.0**, min heldout signature score **0.99999994**, heldout function error **0.0** |
| real-weight transplant positive | 64/64 real-neuron transplants восстановлено; recall **1.0**, precision **1.0**, min heldout score **0.99999988**, heldout function error **0.0** |
| independent random negative | **0** valid edges; max exact heldout score **0.005848**; compression duplicates **0** |

Positive controls подтверждают, что pipeline действительно восстанавливает перестановки и reciprocal scales, включая real BF16 neuron distribution. Negative control не даёт false positives.

## Real checkpoint measurements

### Pair-level structural similarity

| comparison | pairs | max exact heldout score | p95 | mean |
|---|---:|---:|---:|---:|
| same layer | 60 | **0.414629** | 0.201794 | 0.016299 |
| cross layer | 216 | **0.240445** | 0.024466 | -0.003935 |
| same expert id across layers | 2 | **0.004025** | 0.003006 | -0.006171 |

Максимум находится далеко от режима permutation-copy и ниже даже слабого threshold 0.5.

### Threshold scan

| min train+heldout score | direction-only edges | valid after reciprocal-scale filter |
|---:|---:|---:|
| 0.95 | 0 | 0 |
| 0.90 | 0 | 0 |
| 0.80 | 0 | 0 |
| 0.70 | 0 | 0 |
| 0.60 | 0 | 0 |
| 0.50 | 0 | 0 |
| 0.40 | 1 | 0 |

Единственное direction-only совпадение при 0.40: layer39 expert30 neuron171 ↔ layer39 expert94 neuron401, heldout cosines gate/up/down = **0.5571/0.6259/0.4146**. Но scale reciprocity product был **0.2471** вместо 1, error **0.7529**, поэтому это не reciprocal-scaled копия. Его heldout neuron replacement relative error составил **1.0146** — замена по норме ошибки сопоставима с полным удалением вклада нейрона, и не является приемлемой.

Другие умеренные candidates в этой же паре экспертов имели replacement errors **0.9960**, **3.3855**, **1.1098**. Это structural correlations, а не reusable neurons.

## Physical storage accounting

Каждый нейрон в исходном BF16 занимает:

- gate row: 2048×2 = 4096 bytes;
- up row: 4096 bytes;
- down column: 4096 bytes;
- total: **12,288 bytes**.

Conservative permutation encoding в измерении:

- canonical BF16 neuron один раз;
- per destination slot: u32 canonical/permutation index + f32 reciprocal scale + u16 source-neuron permutation index;
- 16 bytes per component header.

| quantity | value |
|---|---:|
| sampled original BF16 bytes | **150,994,944** |
| permutation encoded bytes | **151,314,432** |
| duplicate/reference slots | **0** |
| compression ratio vs original | **0.9978886x** |
| encoded/original size ratio | **1.0021159** |
| duplicate fraction required for 2x in this layout | **50.1463%** |
| observed duplicate fraction | **0%** |

Так как valid duplicates отсутствуют, исходное representation меньше encoded representation на **319,488 bytes**. Ошибка original равна нулю по построению; ошибка permutation-reconstruction тоже нулевая только потому, что ни один нейрон не был заменён — это не успех сжатия.

## Вывод по критерию 2x

**Критерий не выполнен и близко не достигнут.** Для 2x более половины neuron slots должны были бы быть valid permuted/reciprocal copies; в sampled original checkpoint таких slots не найдено вообще. Positive controls исключают тривиальное объяснение «detector не умеет находить перестановки».

## Limitations и unknowns

1. Выборка мала: 24/10,240 main experts. Полный exhaustive scan checkpoint не выполнялся из-за запрета скачивать checkpoint целиком.
2. Function probes были synthetic Gaussian; не использовались реальные routed hidden activations или end-to-end logits/PPL.
3. Проверен именно заявленный механизм: permutation + reciprocal scaling. Nonlinear reparameterizations, rotations, shared subspaces, vector quantization или diverged common initialization этим тестом не опровергаются.
4. Routing-frequency strata взяты из existing calibration routing summary и нужны только для representative expert selection; это не утверждение о production routing distribution.
5. Cross-layer comparison не показал shared structural copies, но sampled cross-layer pairs тоже ограничены.

## Artifacts и reproduction

Raw measurements:

- `results/phase2d/permutation_redundancy.json` — summary, verdict, controls, compression/error metrics;
- `results/phase2d/permutation_pair_stats.json` — per-expert-pair stats;
- `results/phase2d/permutation_candidate_matches.json` — exact candidate records;
- `results/phase2d/permutation_candidate_matches.csv` — CSV version.

Воспроизводимый script:

```bash
PYTHONPATH=src python3 experiments/phase2d_permutation_redundancy.py
```

Explicit settings final run:

```bash
PYTHONPATH=src python3 experiments/phase2d_permutation_redundancy.py \
  --layers 0 10 20 39 \
  --experts-per-layer 6 \
  --projection-dim 256 \
  --screen-threshold 0.30
```

Fresh run создаёт local HF metadata/slice cache under `data/phase2d_hf_cache/`; этот cache игнорируется git и не является deliverable.
