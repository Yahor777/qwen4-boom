# Phase 4 Agent 3 — Usage-Aware Hybrid PLE Compression: DECISION

Дата: 2026-12-09
Ветка: `devin/phase4-ple-hybrid`
Источник модели: `Qwen/Qwen4-35B-A3B`, pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`
Режим: CPU-only; GPU-процессы не запускались; полный checkpoint не скачивался.

## 1. Короткий ответ на главный вопрос

**Нет.** В выполненном bounded real-row screen exact hot rows + дешёвая sparse reconstruction **не сохраняет качество PLE лучше Scalar1** на редких, unseen и multilingual/math rows.

Количественный verdict:

- **NO-GO для масштабирования hybrid exact+sparse метода в текущей формулировке.**
- **INCONCLUSIVE/BLOCKED для end-to-end качества**, потому что полный teacher/runtime на этой машине отсутствует; end-to-end NLL/PPL/KL для hybrid не измерены.
- Это не GO: заранее зафиксированный необходимый row/proxy gate провален с большим запасом, поэтому отсутствие end-to-end run не делает результат неопределённым в положительную сторону.

Главное численное противоречие метода:

| Метрика target `f=1%, k=3, R=65536, locally-linear` | Hybrid | Scalar1 | Hybrid/Scalar1 |
|---|---:|---:|---:|
| Physical size, bytes/row | **14.670832473** | 18.000000 | **0.815×** |
| Frequency-weighted projection error¹ | **0.517601** | 0.565037 | **0.916× лучше** |
| Unseen-calibration rows projection error | **0.838929** | 0.573556 | **1.463× хуже** |
| Heldout singleton rows projection error | **0.813896** | 0.572976 | **1.420× хуже** |
| Worst-domain projection error (Russian) | **0.839220** | 0.577918 | **1.452× хуже** |

¹ В скрипте это usage-weighted mean с весом `max(heldout_count,1)`; поэтому unseen rows не имеют нулевой вес. Даже эта aggregate-метрика выглядит лучше только из-за exact hot rows и скрывает провал на редком хвосте.

Даже после добавления **generous calibration-coverage upper bound**, который без использования validation сохраняет exact вообще все строки, виденные в calibration, результат остаётся NO-GO:

| Upper bound `f=1%, k=3` | Hybrid upper | Scalar1 | Ratio |
|---|---:|---:|---:|
| Exact hit среди seen-in-calibration eval rows | **100.000%** | — | — |
| Exact hit среди unseen-calibration eval rows | 1.976% | — | — |
| Frequency-weighted projection error | **0.373026** | 0.565037 | **0.660× лучше** |
| Unseen projection error | **0.839719** | 0.573556 | **1.464× хуже** |
| Singleton projection error | **0.765969** | 0.572976 | **1.337× хуже** |
| Worst-domain projection error | **0.817218** | 0.577918 | **1.414× хуже** |

Следовательно, проблема не только в субоптимальном выборе exact rows. Основная проблема — сама sparse reconstruction unseen/rare rows.

## 2. Что именно исследовано

Выполнены исследования, запрошенные как Experiment A/B/C:

1. **Exact row retention** для fractions `0.1%`, `1%`, `10%`.
2. **Sparse reconstruction** для `k=1,2,3`:
   - nearest-neighbor с uniform coefficients;
   - locally linear least-squares coefficients, BF16-rounded.
3. **Hybrid exact+sparse** при fixed physical byte accounting.
4. Selection по calibration-only признакам:
   - usage frequency;
   - projection sensitivity;
   - domain breadth;
   - local density/reconstruction potential.
5. Reference dictionaries:
   - calibration-fit `4096`;
   - random block + sensitivity score `4096/16384/65536`, с исключением всех heldout rows.
6. Дополнительный diagnostic upper bound: exact retention всех calibration rows, если они помещаются в budget, остаток capacity заполняется sensitivity/density.
7. Synthetic in-memory lookup microbenchmark для предложенного physical layout.

Не выполнялось:

- обучение или fine-tuning;
- GPU validation;
- построение полного serialized PLE artifact;
- end-to-end hybrid PPL/KL;
- long-context evaluation.

Причина: предварительный необходимый gate провален, а полного teacher/runtime на машине нет. По условиям Phase 4 масштабирование после такого результата запрещено без нового доказательства.

## 3. Источники данных и контроль утечек

### 3.1 Домены и split

Использованы семь доменов:

- English;
- Russian;
- Polish;
- Math;
- Python;
- JavaScript;
- Structured JSON/tool.

Для каждого текста первая половина символов использована как **calibration**, вторая как **heldout**. Validation/test для selection, frequency selection, threshold tuning или обучения не использовались.

Union statistics:

| Показатель | Значение |
|---|---:|
| Calibration union unique rows | 78,783 |
| Heldout union unique rows | 82,257 |
| Unique overlap | 10,969 |
| Доля heldout unique rows, виденных в calibration | **13.335%** |
| Доля heldout accesses, относящихся к calibration rows | **28.490%** |

Per-domain unique-row overlap:

| Domain | overlap heldout unique |
|---|---:|
| English | 12.406% |
| Russian | 5.771% |
| Polish | 7.642% |
| Math | 4.638% |
| Python | 13.727% |
| JavaScript | 25.807% |
| Structured JSON | 77.500% |

Это подтверждает структурную проблему exact retention: в большинстве нетривиальных доменов heldout rows в основном новые.

### 3.2 Leakage audit

Независимый validator `experiments/phase4/ple_hybrid/validate_phase4_results.py` проверил:

- повторное вычисление dataset hashes и split;
- использование именно тех `reference_blocks/rows_per_block`, которые записаны в manifest;
- непустой target reference dictionary (`65,536` rows);
- overlap random references с heldout как statistic split-independent sample;
- target physical bytes независимой формулой;
- допустимые evidence labels;
- отсутствие end-to-end metrics, ошибочно помеченных как row screen;
- непустые raw/aggregate outputs.

Итог аудита: **10/10 checks passed**, `results/phase4/ple_hybrid/AUDIT.json`.

Важная methodological correction после review: первоначальная фильтрация random references по heldout membership сама являлась использованием evaluation split и поэтому удалена. Теперь reference sample строго split-independent. В нём есть **34** случайных overlap rows из 67,584; ожидание для random sample — **34.745**, upper audit bound — **104.234**. Это не leakage: overlap не использовался для selection. В eval sample ровно **1** row входит в target reference dictionary. Sensitivity без этой row почти не меняет результат: target unseen error `0.839324` вместо `0.838929`, singleton `0.814285` вместо `0.813896`; verdict не меняется.

## 4. Exact physical byte accounting

Target layout: `f=1%`, `k=3`, `R=65536`, locally linear BF16 coefficients.

| Компонент | Bytes |
|---|---:|
| Header | 64 |
| Exact bitmap для 160,003,584 rows | 20,000,448 |
| Block rank directory, uint32 на 4096 rows | 156,256 |
| Exact rows: 1,600,036 × 256 | 409,609,216 |
| Shared reference rows: 65,536 × 256 | 16,777,216 |
| Sparse records: 158,403,548 × 12 | 1,900,842,576 |
| **Total** | **2,347,385,776 bytes** |
| **Bytes/row** | **14.670832473** |
| **GiB** | **2.186173365** |

Sparse record для `k=3`:

- 3 × uint16 reference index = 6 bytes;
- 3 × BF16 coefficient = 6 bytes;
- total 12 bytes/non-exact row.

Bitmap + block rank directory позволяет direct random access без decompress всей таблицы: rank даёт базовое число exact rows до block, далее требуется popcount не более одного 4096-bit block. Полный serializer/reader не строился, потому что quality gate провален.

Для сравнения:

| Метод | bytes/row | total decimal GB | total GiB |
|---|---:|---:|---:|
| BF16 PLE | 256 | 40.960918 | 38.147827 |
| Scalar4 affine | 68 | 10.880244 | 10.133017 |
| zstd64 Scalar4 projection | 63.845919 | 10.215576 | 9.513996 |
| Scalar2 | 34 | 5.440122 | 5.066508 |
| Scalar1 | 18 | 2.880065 | 2.682269 |
| Hybrid target | **14.670832** | **2.347386** | **2.186173** |

Размер hybrid target — **81.505% от Scalar1**, экономия 532,678,736 bytes.

## 5. Полные ключевые результаты hybrid screen

Полные 118 aggregate rows и 171,904 raw row records находятся в:

- `results/phase4/ple_hybrid/HYBRID_AGGREGATE.csv`
- `results/phase4/ple_hybrid/HYBRID_ROW_MEASUREMENTS.csv`
- compact summary: `results/phase4/ple_hybrid/KEY_RESULTS.json`

### 5.1 Baselines и target

Projection-relative error — **SURROGATE** метрика: норма ошибки после реальных `key_proj`/`value_proj` layer-1 относительно нормы исходной строки. Это не KL/NLL и не end-to-end validation.

| Method | bytes/row | mean | freq-weighted | unseen | singleton | worst-domain |
|---|---:|---:|---:|---:|---:|---:|
| BF16 exact | 256 | 0 | 0 | 0 | 0 | 0 |
| Scalar1 Lloyd/RMS | 18.000000 | 0.571083 | 0.565037 | 0.573556 | 0.572976 | 0.577918 |
| Scalar2 Lloyd/RMS | 34.000000 | 0.317366 | 0.312037 | 0.319831 | 0.319134 | 0.323223 |
| Scalar4 affine | 68.000000 | 0.091535 | 0.089460 | 0.092392 | 0.092215 | 0.093222 |
| Exact-only `f=1%` | 2.685977 | 0.869695 | 0.601517 | 0.979304 | 0.948877 | 0.973958 |
| Sparse-only LL `k=3`, no exact | 12.230832 | 0.848807 | 0.829147 | 0.854773 | 0.853880 | 0.859855 |
| Hybrid nearest uniform `f=1%, k=3` | 8.730832 | 0.750852 | 0.521045 | 0.844063 | 0.818887 | 0.843985 |
| Hybrid locally-linear target `f=1%, k=3` | **14.670832** | **0.746188** | **0.517601** | **0.838929** | **0.813896** | **0.839220** |
| Hybrid calibration-coverage upper bound | **14.670832** | **0.664648** | **0.373026** | **0.839719** | **0.765969** | **0.817218** |

Интерпретация:

- exact-only почти эквивалентен zero-fill на unseen/singleton rows;
- sparse reconstruction сама по себе плохая;
- exact hot rows улучшают aggregate/frequency-weighted metrics, но почти не помогают unseen rows;
- даже upper bound со 100% exact hit на seen calibration rows не проходит rare/unseen/domain gate.

### 5.2 Exact-hit breakdown

Primary calibration-only combined selector:

| Fraction | all eval rows | seen-in-calibration | unseen-in-calibration | heldout singleton |
|---|---:|---:|---:|---:|
| 0.1% | 9.829% | 45.893% | 0.329% | 2.484% |
| 1% | 13.031% | 54.643% | 2.070% | 5.112% |
| 10% | 24.460% | 67.500% | 13.123% | 16.101% |

Calibration-coverage upper bound:

| Fraction | all eval rows | seen-in-calibration | unseen-in-calibration | heldout singleton |
|---|---:|---:|---:|---:|
| 0.1% | 21.035% | 100.000% | 0.235% | 9.221% |
| 1% | 22.413% | **100.000%** | **1.976%** | **10.655%** |
| 10% | 31.162% | 100.000% | 13.029% | 20.401% |

Ключевой вывод: unseen rows нельзя “выбрать заранее” по calibration frequency. Их можно покрыть только случайно или через общее качество reconstruction.

### 5.3 k scaling

`f=1%`, `R=65536`, locally linear:

| k | bytes/row | mean | freq-weighted | unseen | singleton | worst-domain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.750832 | 0.820613 | 0.568640 | 0.922820 | 0.895552 | 0.921611 |
| 2 | 10.710832 | 0.780652 | 0.541341 | 0.877577 | 0.851570 | 0.875233 |
| 3 | 14.670832 | 0.746188 | 0.517601 | 0.838929 | 0.813896 | 0.839220 |

`k=1→3` улучшает ошибку, но недостаточно и с затуханием. Даже `k=3` в 1.46× хуже Scalar1 на unseen. Нет основания предполагать, что `k>3` даст нужный разрыв в разумном размере: дополнительные coefficients/index bytes быстро приближают формат к Scalar2/Scalar4.

### 5.4 Nearest-neighbor versus locally linear

`f=1%, k=3, R=65536`:

| Method | bytes/row | mean | unseen | worst-domain |
|---|---:|---:|---:|---:|
| Nearest-uniform | 8.730832 | 0.750852 | 0.844063 | 0.843985 |
| Locally linear | 14.670832 | 0.746188 | 0.838929 | 0.839220 |

Locally linear лишь немного лучше, несмотря на +6 bytes/non-exact row для BF16 coefficients. Это опровергает гипотезу, что небольшие least-squares coefficients существенно решают reconstruction problem.

### 5.5 Reference dictionary scaling

`f=1%, k=3`, locally linear:

| Dictionary | unseen | worst-domain |
|---|---:|---:|
| calibration-fit 4096 | 0.890891 | 0.896830 |
| random block score 4096 | 0.838767 | 0.839279 |
| random block score 16384 | 0.826994 | 0.826117 |
| random block score 65536 | 0.838929 | 0.839220 |

Увеличение reference dictionary с 4096 до 65536 не даёт монотонного или существенного улучшения. Это согласуется с высокой размерностью rows: nearest-neighbor geometry здесь слабая, и простое увеличение reference count не решает проблему.

### 5.6 Exact fraction scaling

`k=3`, `R=65536`, locally linear:

| Exact fraction | bytes/row | mean | freq-weighted | unseen | singleton | worst-domain |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 12.230832 | 0.848807 | 0.829147 | 0.854773 | 0.853880 | 0.859855 |
| 0.1% | 12.474833 | 0.772594 | 0.556226 | 0.852486 | 0.835209 | 0.847727 |
| 1% | 14.670832 | 0.746188 | 0.517601 | 0.838929 | 0.813896 | 0.839220 |
| 10% | 36.630832 | 0.652942 | 0.420141 | 0.749939 | 0.725010 | 0.763627 |

Даже `10%` exact rows при 36.63 bytes/row остаётся намного хуже Scalar2 (34 bytes/row, unseen 0.319831) и Scalar1 на unseen. Exact retention не является экономичным способом покрытия длинного хвоста.

### 5.7 Domain-specific results target

`f=1%, k=3`, locally linear против Scalar1:

| Domain | Hybrid projection | Scalar1 projection | Hybrid/Scalar1 |
|---|---:|---:|---:|
| Structured JSON | **0.441458** | 0.558366 | **0.791× лучше** |
| JavaScript | 0.781938 | 0.574745 | 1.360× хуже |
| Python | 0.768895 | 0.566560 | 1.357× хуже |
| English | 0.781711 | 0.576125 | 1.357× хуже |
| Math | 0.795789 | 0.570978 | **1.394× хуже** |
| Polish | 0.812821 | 0.572871 | **1.419× хуже** |
| Russian | 0.839220 | 0.577918 | **1.452× хуже** |

Единственное исключение — structured JSON, где 77.5% heldout unique rows пересекаются с calibration. Это не переносится на math/multilingual/code и не выполняет worst-domain gate.

## 6. Сравнение с Phase 3 baselines и end-to-end evidence

Извлечённая machine-readable таблица: `results/phase4/ple_hybrid/PHASE3_E2E_BASELINE_COMPARISON.csv`.

Важное ограничение всех этих end-to-end данных: они использовали IQ3 core + exact/replaced PLE side file и **не являются доказательством качества относительно полной BF16 модели**.

### 6.1 Scalar1/Scalar2 corrected math probe

На исправленном math probe Phase 2C:

| Method | bytes/row | Mean PPL(Q) | Mean PPL(base) | mean ln ratio / ΔNLL | mean KLD | p90 KLD | max KLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scalar1 | 18 | 1.441939 | 1.444411 | -0.001713 | 0.003002 | 0.006306 | 0.597826 |
| Scalar2 | 34 | 1.443975 | 1.444411 | -0.000302 | 0.001805 | 0.004434 | 0.106696 |

**Исправление исходной посылки:** утверждение об “измеренном ухудшении PPL примерно на 3.64%” для Scalar1 не подтверждается исправленными artifacts. В corrected probe Scalar1 имеет mean PPL ratio `1.441939/1.444411 = 0.998289`, то есть немного ниже baseline, а mean KLD `0.003002`. Число `0.003640` в старых artifacts было absolute PPL difference на ошибочном `answer2` probe, не 3.64% degradation.

### 6.2 Scalar4 и adaptive scalar4

`scalar_affine_row4` при 68 bytes/row имеет гораздо лучший row/proxy error (`0.091535` mean) и measured end-to-end mean KLD на семи доменах от `0.001683` JSON до `0.049613` Polish. Примеры:

| Domain | Scalar4 PPL | Scalar4 mean KLD | p90 KLD | max KLD |
|---|---:|---:|---:|---:|
| English | 7.592193 | 0.033653 | 0.075870 | 1.125043 |
| Russian | 11.250262 | 0.038320 | 0.093679 | 0.689700 |
| Polish | 5.607880 | 0.049613 | 0.098296 | 2.348974 |
| Math | 2.180192 | 0.017917 | 0.025788 | 0.657144 |
| Python | 2.814176 | 0.010820 | 0.039988 | 0.173854 |
| JavaScript | 1.810387 | 0.022256 | 0.055375 | 0.344255 |
| JSON | 1.183165 | 0.001683 | 0.003715 | 0.064635 |

`adaptive_scalar4_recurrent_exact` показывает, что usage-aware adaptation может работать, когда **все rows всё ещё получают разумную scalar quantization**, а часть hot/recurrent rows сохраняется exact. Это принципиально отличается от проверенного здесь hybrid: в hybrid unseen rows заменяются плохой nearest/linear reconstruction, а не scalar-quantized representation.

## 7. Runtime, memory и latency evidence

| Metric | Статус для hybrid target |
|---|---|
| Physical artifact size | **ANALYTICAL exact accounting**: 2,347,385,776 bytes |
| Peak RSS serialized artifact | **BLOCKED** — artifact не построен из-за failed quality gate |
| Peak VRAM | Не применимо/не измерено; GPU не использовался |
| Model loading time | **BLOCKED** — нет complete runtime artifact |
| Prefill tok/s | **BLOCKED** |
| Decode tok/s | **BLOCKED** |
| Random-access disk latency | **BLOCKED** для candidate artifact |
| Lookup arithmetic cost | **MEASURED synthetic microbenchmark only** |

Synthetic in-memory microbenchmark, `results/phase4/ple_hybrid/HYBRID_DECODE_BENCH.csv`:

| Lookup | ns/lookup |
|---|---:|
| nearest-uniform k1/k2/k3 | 285.190 / 615.705 / 1547.033 |
| locally-linear k1/k2/k3 | 362.848 / 612.226 / 2053.050 |
| scalar1 naive portable decode | 1372.296 |

Интерпретация строго ограничена: это arithmetic/addressing в уже resident memory, не model decode tok/s и не disk latency. Если грубо умножить 2.053 µs на 16 PLE row lookups/token, получается theoretical arithmetic-only ceiling около 30k token-positions/s для lookup part; это **ANALYTICAL extrapolation**, не evidence achievable model decode.

Cache usage исследования: около 134,666,378 bytes (~0.125 GiB), ниже лимита 2 GiB. Использовались HTTP range reads отдельных rows/tensors; полный checkpoint не скачивался.

## 8. Опровергнутые гипотезы

1. **Exact hot rows достаточно для качества.** Опровергнуто: exact-only `f=1%` имеет unseen error `0.979304`, почти zero-fill.
2. **Frequency/usage exact retention поможет редким heldout rows.** Опровергнуто: даже upper bound сохраняет exact только 1.976% unseen eval rows; большинство unseen заранее неизвестны.
3. **k≤3 nearest/locally-linear reconstruction достаточно.** Опровергнуто: unseen error `0.838929` против `0.573556` у Scalar1.
4. **Locally linear coefficients существенно лучше uniform nearest.** В основном опровергнуто: улучшение незначительное и не меняет verdict.
5. **Увеличение shared reference rows решит проблему.** Не подтверждено: scaling 4096→65536 не даёт монотонного выигрыша.
6. **Aggregate/frequency-weighted metric достаточна.** Опровергнуто: target frequency-weighted лучше Scalar1 на 8.4%, но unseen/singleton/worst-domain хуже на 42–45%.
7. **Structured JSON success переносится на общие домены.** Не подтверждено: JSON выигрывает из-за 77.5% overlap, но math/Russian/Polish существенно хуже.

## 9. Что заслуживает продолжения

Не продолжать без новой идеи:

- exact rows + nearest sparse reconstruction в текущем виде;
- простое увеличение reference count;
- `k>3` как очевидное решение — bytes растут, а доказательства достаточной ошибки нет.

Возможные направления, если вообще продолжать PLE compression:

1. **Hybrid scalar quantization + exact hot rows**, где каждая unseen row сохраняет собственное scalar-quantized representation, а exact rows лишь улучшают hot subset. Это ближе к successful `adaptive_scalar4_recurrent_exact`, но требует точного byte accounting.
2. **Learned residual/codebook reconstruction**, только если есть новый bounded feasibility signal на unseen rows, не calibration rows.
3. **Domain-aware or context-aware references** с нетривиальной geometry, не обычный nearest-neighbor в raw 128-D space.
4. **Полный отказ от сохранения всех possible rows** и redesign PLE indexing/hash semantics — но это уже изменение архитектуры, выходящее за рамки данного agent task.

## 10. Количественный GO/NO-GO

Заранее зафиксированный gate в `PLAN.md`:

`f=1%, k≤3`, physical size `<18 bytes/row`, projection error не хуже Scalar1 одновременно по frequency-weighted, unseen, singleton и worst-domain.

Результат:

| Criterion | Required | Observed | Pass? |
|---|---:|---:|---|
| Size | <18 bytes/row | 14.670832 | **YES** |
| Frequency-weighted | ≤0.565037 | 0.517601 | **YES** |
| Unseen | ≤0.573556 | 0.838929 | **NO** |
| Singleton | ≤0.572976 | 0.813896 | **NO** |
| Worst-domain | ≤0.577918 | 0.839220 | **NO** |

Итог:

- **NO-GO для scaling exact+sparse hybrid PLE в текущей формулировке.**
- **INCONCLUSIVE/BLOCKED для end-to-end hybrid quality**, потому что end-to-end run не выполнялся; это не positive evidence.
- **Нет основания запрашивать GPU slot** для этого метода на основании текущих данных.

## 11. Точные ограничения метода и этого исследования

1. Projection-weighted row error — **SURROGATE**, не KL/NLL.
2. Eval sample — 2,686 unique union rows, по 384 sampled rows на домен до dedup; не вся таблица.
3. Calibration corpus небольшой; overlap statistics зависят от выбранных prompts.
4. Random reference rows не являются полноценным learned dictionary.
5. Полный random-access serializer/reader не построен; physical size рассчитан точно для специфицированного layout, но runtime correctness не проверена end-to-end.
6. Decode benchmark synthetic in-memory; не учитывает page faults, SSD, cache misses и полный model runtime.
7. BF16 teacher checkpoint не доступен локально; все Phase 3 end-to-end comparisons ограничены IQ3-core harness.
8. Structured JSON нетипично repetitive и не должен экстраполироваться на общее качество.
9. Не исследовались обученные dictionaries, residual quantization или изменение hash semantics.

## 12. Воспроизведение

Из корня репозитория на ветке `devin/phase4-ple-hybrid`:

```bash
# unit tests layout/hash/basic byte accounting
PYTHONPATH=.:src pytest -q tests/test_phase4_ple_hybrid.py

# bounded screen; uses cached rows after first run, otherwise HTTP range reads
python3 experiments/phase4/ple_hybrid/hybrid_ple_screen.py \
  --out-dir results/phase4/ple_hybrid

# compact key-result summary
python3 experiments/phase4/ple_hybrid/summarize_phase4_results.py

# independent audit
python3 experiments/phase4/ple_hybrid/validate_phase4_results.py

# extract read-only Phase 3 baseline comparisons
python3 experiments/phase4/ple_hybrid/extract_phase3_baselines.py

# synthetic lookup microbenchmark
gcc -O3 -mavx2 -mfma -Wall -Wextra \
  -o /tmp/hybrid_decode_bench \
  experiments/phase4/ple_hybrid/hybrid_decode_bench.c
/tmp/hybrid_decode_bench
```

Seed: `20261209`. Revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.

## 13. Git/artifacts

Branch: `devin/phase4-ple-hybrid`
Target PR base: `devin/phase2c-sensitivity-codec`
Commit SHA: точный HEAD фиксируется в PR description; self-reference внутри committed файла невозможна. Проверка: `git rev-parse HEAD`.

Основные artifacts:

- `research/phase4/ple_hybrid/PLAN.md`
- `research/phase4/ple_hybrid/DECISION.md`
- `experiments/phase4/ple_hybrid/hybrid_ple_screen.py`
- `experiments/phase4/ple_hybrid/summarize_phase4_results.py`
- `experiments/phase4/ple_hybrid/validate_phase4_results.py`
- `experiments/phase4/ple_hybrid/extract_phase3_baselines.py`
- `experiments/phase4/ple_hybrid/hybrid_decode_bench.c`
- `tests/test_phase4_ple_hybrid.py`
- `results/phase4/ple_hybrid/RUN_MANIFEST.json`
- `results/phase4/ple_hybrid/HYBRID_AGGREGATE.csv`
- `results/phase4/ple_hybrid/HYBRID_ROW_MEASUREMENTS.csv`
- `results/phase4/ple_hybrid/KEY_RESULTS.json`
- `results/phase4/ple_hybrid/PHASE3_E2E_BASELINE_COMPARISON.csv`
- `results/phase4/ple_hybrid/HYBRID_DECODE_BENCH.csv`
- `results/phase4/ple_hybrid/AUDIT.json`
