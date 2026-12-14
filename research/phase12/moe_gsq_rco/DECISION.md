# Phase 12 DECISION — Quality-first MoE compression (GSQ-RCO anchored)

Статус: MEASURED на canonical layer-10 capture (+ layers 0/20/39 multi-layer check),
CPU-only, document/chunk-safe splits, exact BF16 reference. validation/test не использовались
для selection или tuning.

## Главный результат фазы

**Production-grade quantization (GSQ-RCO) измерена локально впервые: чистая квантизация
всех 256 экспертов даёт local mixture relL2 0.247 (IQ2_S, 2.75bpw) / 0.238 (IQ3_XXS, 3.25bpw)
при downstream recovery 95.3%/100.2% (измерено ISTA-DASLab на 5 benchmarks).**

Это калибровочный якорь всей программы: local relL2 ≈0.24-0.25 соответствует почти полному
сохранению downstream качества. Исторические gates (mean ≤0.05/p90 ≤0.10) никогда не были
достижимы ни одним методом и не нужны для downstream-near-perfect — они измеряют другое.
Caveat: capture является surrogate (GGUF research model), не full-BF16 teacher; соотношение
получено на одном diagnostic layer.

## Решающее бюджетное противоречие (для user/Agent1/Agent3)

| компонент | bytes |
|---|---:|
| experts 40 слоёв, 256 экспертов, IQ2_S allocation | 10.08 GB |
| attention/ssm/output/misc (non-expert, quantized) | ~2.3 GB |
| token embedding BF16 | 1.02 GB |
| **итого без n-gram** | **~13.4 GB** |
| n-gram embedding table Q8 (минимум published) | +21.76 GB |
| n-gram embedding table BF16 | +40.96 GB |

Даже самый маленький production build IQ2_S НЕ помещается в 10 GB до учёта n-gram таблицы.
n-gram таблица одна в 2-4 раза превышает весь бюджет. Без радикального решения n-gram
(pruning rows / factorization / отказ) полная модель ≤10GB недостижима независимо от
качества экспертного сжатия. Byte accounting всех предыдущих фаз n-gram не учитывал —
бюджеты требуют пересмотра совместно с Agent3.

## Prune-on-quant rate-distortion (MEASURED, layer 10, IQ2_S, validation/test mean)

| config | val mean | val p90 | expert bytes (40 layers proj.) |
|---|---:|---:|---:|
| k256 quant-only | 0.2474 | 0.288 | 10.08 GB |
| k224 | 0.253 | 0.294 | 8.82 GB |
| k192 | 0.265 | 0.315 | 7.56 GB |
| k160 | 0.296-0.313 | 0.41-0.47 | 6.30 GB |

Marginal cost прунинга поверх квантизации мала до k192 (+0.018), растёт к k160 (+0.05).
Selections frequency/influence/domain почти одинаковы при k≥192 (routing сильно
сконцентрирован: даже frequency k224 сохраняет 99.7% routing mass всех доменов);
domain-protected выигрывает только при агрессивном k160+ ниже.
Проекция байтов: uniform scaling per-layer RCO bytes по k/256.

Сценарий k160 uniform: experts 6.3 + non-expert 2.3 + embedding 1.0 ≈ 9.6GB — формально
в бюджете БЕЗ n-gram. Качество: local 0.30 — за пределами калиброванной зоны (0.24≈95%+),
требует downstream validation до любых выводов.

## Non-uniform allocation (из RCO analysis)

RCO распределяет precision highly non-uniform: per-layer expert bytes 0.174-0.346 GB (2x
разброс); layer 0 получил IQ1_M gate/up (1.75bpw), layer 20 — IQ3_S everywhere (3.44bpw).
Это прямое evidence что sensitivity к квантизации сильно различается по слоям — и,
вероятно, допустимый expert count тоже. LAYER_ALLOCATION.json содержит полное распределение.

## Что НЕ сделано (и почему)

- Progressive recovery на student hidden states: BLOCKED — captures существуют только для
  слоёв 0/10/20/39 (не consecutive). GPU_TASKS.json описывает bounded capture jobs для
  GPU-агента (слои 9-12).
- Downstream KLD/PPL: нет GPU у Agent2; job описан в GPU_TASKS.json для Agent4.
- Полный 40-слоевый packed candidate: extraction pipeline поддерживает любой слой
  range-запросами; full streaming builder — следующий шаг после выбора кандидата.

## Следующие шаги по приоритету

1. Multi-layer validation local floor (layers 0/20/39) — выполняется.
2. Выбор primary candidate для Agent1: предварительно k192-224 influence на IQ2_S allocation
   + quant-only control k256.
3. n-gram стратегия — эскалация к user/Agent3: без неё бюджет невыполним.
4. Progressive recovery после capture jobs.

## Multi-layer measurements (MEASURED, финал фазы)

Quant-only floor и prune cost по слоям (validation relL2, IQ2_S allocation):

| layer | allocation | floor k256 | k224 | k192 | prune cost k192 |
|---:|---|---:|---:|---:|---:|
| 0 | IQ1_M gate/up, IQ2_XS down | 0.245 | 0.2453 | 0.2507 | +0.006 |
| 10 | IQ2_XS/IQ3_S | 0.247 | 0.253 | 0.2645 | +0.018 |
| 20 | IQ3_S all | 0.174 | 0.194 | 0.210 | +0.036 |
| 39 | IQ3_S all | 0.128 | 0.129 | 0.137 | +0.009 |

**Layer sensitivity к pruning неоднородна в 6 раз**: средние слои (20) дороже всего,
крайние (0/39) почти бесплатны. Это первое measured обоснование non-uniform expert count:
равномерное k192 тратит качество в middle layers, где pruning дорог, и недоиспользует
cheap pruning в ранних/поздних. LAYER_ALLOCATION.json содержит RCO precision allocation;
объединённый бюджет precision×count остаётся работой для совместной оптимизации с Agent3
(validation captures есть только для слоёв 0/10/20/39 — non-uniform count по остальным
36 слоям не проверяем локально).

Zero-copy pruning verified: per-expert contiguous block-aligned byte ranges в GGUF expert
tensors позволяют вырезать экспертов без реквантизации — conformance: все 192 эксперта
byte-exact против full dequant (build_pruned_gguf.py).

## Финальный verdict

**NO-GO для цели ≤10GB полной модели при сохранении интеллекта — по бюджетной арифметике,
не по качеству quantization.** Quality-first подход фазы успешен: production GSQ-RCO
измерен, quant floor установлен, pruning cheap-to-moderate при правильном allocation.
Но: experts-only 10.08GB (лучший published allocation) уже превышает весь бюджет,
а n-gram table (21.76GB минимум) делает полную модель физически невозможной в ≤10GB
без принципиально нового решения n-gram компонента. Единственный путь внутри бюджета —
агрессивный pruning (k96-128) с non-uniform allocation, чья downstream цена неизвестна
и требует Agent4 KLD/PPL — progressive recovery остаётся BLOCKED за отсутствием
consecutive-layer captures (GPU_TASKS.json подготовлен).

Все числа MEASURED если не указано PROJECTED. Полный pareto: results/phase12/moe_quality/MOE_PARETO.csv.
