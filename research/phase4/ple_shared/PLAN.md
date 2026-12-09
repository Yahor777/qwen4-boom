# Phase 4 Agent 4 — Shared Compositional PLE Representations

## Статус документа

Этот план записан **до получения результатов Phase 4**. Пороги GO/NO-GO ниже не подбираются постфактум.

## Исследовательский вопрос

Можно ли отказаться от независимого хранения каждой из 160,003,584 строк PLE `(128 x BF16)` и заменить её compact shared representation с bounded random access без разрушения качества?

Проверяются только два направления:

1. **Track A:** additive neural dictionary / residual additive quantization / reduced-width CARVQ-style decoder.
2. **Track B:** deterministic frequency-adaptive multi-hash shared tables.

Полная компрессия модели, production runtime, full fine-tuning и обучение Qwen4 с нуля не входят в задачу.

## Жёсткие ограничения

- Ветка: `devin/phase4-ple-shared`, база `devin/phase2c-sensitivity-codec`.
- `main` не изменяется; чужие ветки не сливаются.
- GPU не используется: есть только один общий GPU-слот для других агентов. Все вычисления Phase 4 Agent 4 — CPU-only.
- Оригинальная модель: `Qwen/Qwen4-35B-A3B`, pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Полный BF16 checkpoint не скачивается. Используются HTTP range reads и локальный уже существующий BF16 PLE artifact только после byte-exact проверки случайных строк против pinned HF checkpoint.
- Локальный HF/row cache: не более 2 GiB. Веса и cache не коммитятся.
- Validation/test не используются для обучения словарей, таблиц, frequency selection или подбора порогов.
- PLE hash semantics не изменяются.
- Полная таблица не декомпрессируется при запуске; lookup должен быть bounded random access.
- Ни один PROJECTED/SURROGATE результат не называется end-to-end validation.

## Данные и leakage policy

Домены минимум: English, Russian, Polish, Math, Python, JavaScript, structured JSON/tool calling.

Для bounded screen используются disjoint textual splits существующих domain probes:

- первая половина каждого domain file — calibration;
- вторая половина — validation/heldout;
- test в этом bounded screen не используется и не подбирается.

Это controlled screen, а не финальный production benchmark. Для каждого домена сохраняются SHA256 входного текста, token count, число unique PLE rows и overlap matrix calibration/validation. Естественное повторение одинаковых n-gram row IDs между непересекающимися текстами не является textual leakage, поэтому отдельно измеряются:

1. exact textual overlap;
2. exact validation chunk in calibration;
3. fraction validation unique rows seen in calibration;
4. качество отдельно на seen-in-calibration и unseen-in-calibration rows.

Если exact textual overlap найден, соответствующий домен исключается из quality claims или помечается leakage-tainted.

## Teacher limitation

Полный BF16 inference недоступен без скачивания 105.842 GiB checkpoint. Поэтому:

- **PLE teacher rows** являются original BF16 rows из pinned checkpoint, проверенными range-read sample;
- **logits/PPL/KL substrate** в end-to-end patch evaluation — IQ3_XXS core + exact BF16 PLE, тот же controlled substrate, что в Phase 3 CPU PLE.

Следствие: end-to-end результаты являются **MEASURED для controlled surrogate runtime**, но **SURROGATE относительно полной BF16 модели**. Это ограничение обязательно указывается во всех выводах. Отсутствие полного BF16 teacher checkpoint является известным blocker для доказательства сохранения качества исходной модели.

## Реализации

### Track A — additive dictionary / residual quantization

Начальный grid:

| config | M | K | index bits/row | index bytes/row | codebook bytes |
|---|---:|---:|---:|---:|---:|
| A-M16-K512 | 16 | 512 | 144 | 18 | 2,097,152 |
| A-M16-K1024 | 16 | 1024 | 160 | 20 | 4,194,304 |
| A-M8-K1024 | 8 | 1024 | 80 | 10 | 2,097,152 |
| A-M8-K256 | 8 | 256 | 64 | 8 | 524,288 |

Метод: usage-weighted greedy residual quantization с optional backfitting. Обучение только на calibration rows. Validation rows кодируются greedy encoder без переобучения codebooks.

Дополнительно, только если базовый additive screen проходит gate:

- residual scalar correction с exact byte accounting;
- reduced-width neural decoder `m ∈ {1,2,4}` для reconstruction одной строки по compact code;
- decoder weights полностью включаются в physical bytes.

### Track B — deterministic multi-hash shared tables

Grid:

- table budgets: 1.0, 1.5, 2.5 decimal GB;
- number of hashes: 4, 8, 10.

Каждая строка `r` отображается детерминированными hash functions в `H` slots в shared BF16 tables. Восстановление — сумма `H` lookup vectors. Per-row indices/metadata не хранятся.

Physical slots вычисляются как `floor(budget / (H * 128 * 2))` на hash table; неиспользуемый remainder фиксируется в accounting. Обучение только calibration distribution. Отдельно измеряются collision/interference, unseen rows, tail error и latency.

## Обязательный physical byte accounting

Для каждого candidate сохраняются отдельно:

- per-row index/code bits;
- exact total index bytes for 160,003,584 rows;
- codebooks/table bytes;
- decoder weights;
- row metadata;
- headers/alignment;
- total PLE-only artifact bytes;
- отдельно complete-model implications, без смешивания с expert-core.

Размеры указываются в decimal bytes и GiB. ANALYTICAL formulas отличаются от MEASURED serialized artifact bytes. Если artifact не сериализован полностью из-за размера, результат помечается PROJECTED и не называется физически построенным полным artifact.

## Metrics

### Reconstruction screen

Для calibration и validation rows:

- mean/median/p90/p99/max relative L2;
- frequency-weighted mean relative L2;
- per-domain mean/p90;
- seen vs unseen calibration row breakdown;
- collision/interference diagnostics для Track B;
- encode/decode rows/s;
- peak RSS;
- exact physical bytes.

Reconstruction L2 — только screen, не quality success.

### End-to-end controlled patch evaluation

Для лучших candidates и baselines на одинаковых probes:

- per-domain NLL и PPL;
- mean/median/p90/max token-level KL;
- delta log-probability;
- top-1 agreement и same-top-p agreement;
- RMS token-probability change;
- model loading time, peak RSS/VRAM, prefill/decode speed, если runtime это корректно измеряет;
- random-access decode latency.

Baselines: BF16 exact, scalar1, scalar2, scalar4, zstd64 scalar4 как reference из Phase 3; при ограниченном бюджете в первую очередь exact/scalar1/scalar4 на controlled probes.

## Заранее фиксированные gates

### Gate S1 — допуск к end-to-end screen

Candidate допускается к bounded end-to-end measurement только если одновременно:

1. total projected physical PLE size не превышает 2.90 decimal GB для основного сравнения со scalar1-size region, либо явно тестируется как smaller-size point;
2. validation frequency-weighted mean relative L2 `<= 0.33`;
3. validation p90 relative L2 `<= 0.45`;
4. unseen-in-calibration validation rows не имеют mean relative L2 более `0.50`;
5. deterministic random-access decode throughput `>= 50,000 rows/s` на CPU VM;
6. нет unpack/format correctness errors в roundtrip tests.

Порог 0.33 выбран заранее как уровень scalar2-class reconstruction error, но при размере около scalar1 или меньше. Это необходимый, но недостаточный screen.

### Gate E1 — качественный GO для shared representation

GO возможен только при выполненном end-to-end controlled measurement и одновременно:

1. max per-domain mean KLD `<= 0.05` nats/token;
2. mean KLD across domains `<= 0.03` nats/token;
3. same-top-p agreement не хуже 92% на каждом general domain;
4. physical PLE size `<= 2.90` decimal GB;
5. decode compute не является bottleneck по Gate S1;
6. unseen rows не показывают catastrophic degradation;
7. roundtrip random access корректен.

Это strong GO. Он означал бы качество уровня scalar4 engineering region при существенно меньшем размере.

### Gate E2 — comparative limited positive result

Если strong GO не достигнут, результат считается limited positive только если candidate при physical size `<=` scalar1 size:

1. имеет mean KLD не более 50% от scalar1 mean KLD на тех же probes;
2. имеет max domain mean KLD не выше scalar1 max;
3. не проигрывает scalar1 by same-top-p более чем на 2 percentage points;
4. не имеет catastrophic unseen-row failure.

Это не production GO, а основание для одного следующего bounded research step.

### NO-GO conditions

NO-GO фиксируется, если:

- ни один candidate не проходит Gate S1;
- candidate проходит reconstruction screen, но не E1/E2;
- multi-hash quality объясняется только seen rows или catastrophic collisions;
- метод требует per-row metadata, уничтожающую size advantage;
- quality improvement виден только по reconstruction L2 без PPL/KL;
- полная таблица должна декомпрессироваться при startup;
- random access невозможен или неоднозначен из-за изменённой hash semantics.

### INCONCLUSIVE conditions

INCONCLUSIVE фиксируется, если невозможно выполнить end-to-end controlled measurement, проверить teacher rows или воспроизводимо сохранить raw artifacts. Отсутствие полного BF16 teacher автоматически ограничивает вывод: даже GO является controlled-surrogate GO, а не доказательством качества полной BF16 модели.

## План bounded execution

1. Verify environment/resources, pinned HF access и local BF16 PLE row fidelity.
2. Build dataset manifest, token traces, leakage audit.
3. Implement byte-accounted serialization/deserialization primitives.
4. Train/evaluate Track A grid on calibration only.
5. Train/evaluate Track B grid on calibration only.
6. Run collision/unseen/tail analysis.
7. Select candidates passing Gate S1; measure scalar1/scalar4/BF16 controlled end-to-end probes.
8. If no candidate passes Gate S1, stop and report NO-GO without expensive fine-tuning.
9. Write `DECISION.md`, raw CSV/JSON, tests, reproduction commands, commit/push and PR target report.

## Seed и воспроизводимость

Primary seed: `20261209`. Каждый script принимает seed explicit argument или использует этот default. В `results/phase4/ple_shared` сохраняются commands, config JSON, dataset hashes, cache size, measured wall time и raw metrics.
