# Phase 3 / CPU1 — глобальный аудит checkpoint и пределов сжатия

## 0. Статус доказательств

Работа выполнена CPU-only. Полный checkpoint не скачивался. Использованы:

1. точный `model.safetensors.index.json` и safetensors headers revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`;
2. HTTP `HEAD` размеры всех 33 shard-файлов;
3. HTTP range reads только маленьких tensor slices;
4. предыдущие результаты Phase 1–2D, PR #1–#6, QMoE audit, permutation redundancy, ASIP, architecture alternatives и route-conditioned GPTQ pilot.

Новые независимые проверки в этом аудите:

- inventory/per-component byte accounting пересчитан напрямую из shard headers, а не скопирован из старых отчётов;
- lossless byte compression проверен zlib/lzma на 12 целых expert slices и 5 PLE row blocks;
- joint compression проверен сравнением `sum(compress(slice_i))` против `compress(concat(slices))`;
- структура PLE проверена на 2,560 sampled rows;
- cross-layer sharing dense `in_proj_qkv` проверен на matched row blocks из трёх layers;
- tying token embedding/lm_head проверен на 128 matched token rows;
- sparse-residual break-even thresholds вычислены отдельной arithmetic проверкой.

Это sample measurements, а не proof for every row of the full checkpoint. Там, где используется старый артефакт, это явно указано.

Воспроизводимые scripts приложены рядом с отчётом:

- `inventory_check.py` — independent checkpoint inventory/HEAD physical sizes, output `inventory.json`;
- `measurement_check.py` — range-read compression/structure/quantization checks, output `measurements.json`;
- `budget_check.py` — exact byte-budget arithmetic, output `BYTE_BUDGET.csv` и `budgets.json`.

Scripts не скачивают full checkpoint. `measurement_check.py` читает только deterministic tensor slices через HTTP range requests; cache находится под ignored `data/hf_cache_phase3/`.

## 1. Изученные предыдущие результаты

| линия работ | главный результат | что закрыто |
|---|---|---|
| Phase 1–2C | strict target NO-GO; лучший confirmed-ish candidate около 20.97 GB | scalar codec tuning, cheap low-rank, cache/batching не решают цель |
| PR #1 critical audit | не найдено ошибки, отменяющей NO-GO | MTP scope inconsistency и KV omission требуют явного accounting |
| PR #2 prior art | единственный sub-1-bit MoE precedent — QMoE на SwitchTransformer | нет переносимого доказательства качества на Qwen4 |
| PR #3 Agent3 | shared weight basis/dictionary/clustering не generalize на heldout experts | cross-expert weight-space sharing как cheap storage lever |
| PR #4 architecture alternatives | strict target невозможен ещё и по compute/RAM/SSD/KV | compression-only путь недостаточен даже при удачном файле |
| PR #5 permutation redundancy | zero validated permutation/reciprocal matches в 24-expert sample | permutation duplication как путь к 2× |
| PR #6 QMoE forensic | Agent4 не реплицировал QMoE; exact QMoE оставался INCONCLUSIVE | методические ошибки Agent4 форензически разделены |
| route-conditioned GPTQ branch | corrected simplified route-conditioned GPTQ: physical 1.747–1.924 bit/param, mean routed error 5.7–5.9%, p99 40%+ | близкий к QMoE post-hoc route-conditioned ternary путь фактически failed |
| ASIP Stage A | mean routed validation error 50–74% даже без coefficient quantization | post-hoc activation-aware shared input projection failed |

Вывод: нельзя честно представить Phase 3 как «ещё одну проверку scalar quantization». Все дешёвые варианты shared basis, permutation, clustering, low-rank, ASIP и simplified GPTQ уже дали negative или catastrophic quality evidence.

## 2. Точная инвентаризация checkpoint

### 2.1 Физический файл против logical payload

Независимый пересчёт:

| величина | bytes | GiB |
|---|---:|---:|
| logical tensor payload / `total_size` | 113,646,523,896 | 105.841573 |
| сумма реальных HEAD sizes 33 safetensors files | 113,646,722,552 | 105.841758 |
| headers + serialization overhead | 198,656 | 0.000185 |

Важно: overhead исходного safetensors — только **198,656 bytes**, то есть около 0.000175% payload. Попытка объяснить провал 10 GB container overhead была бы фундаментально неверной.

### 2.2 Компоненты checkpoint

| компонент | tensors | params | BF16 payload bytes | GiB | share |
|---|---:|---:|---:|---:|---:|
| main routed experts L0–39 | 80 | 32.212254720B | 64,424,509,440 | 60.000 | 56.688% |
| PLE ngram table | 128 | 20.480458752B | 40,960,917,504 | 38.148 | 36.042% |
| linear attention | 270 | 1.011553920B | 2,023,107,840 | 1.884 | 1.780% |
| MTP routed experts | 2 | 0.805306368B | 1,610,612,736 | 1.500 | 1.417% |
| lm_head | 1 | 0.508559360B | 1,017,118,720 | 0.947 | 0.895% |
| token embedding | 1 | 0.508559360B | 1,017,118,720 | 0.947 | 0.895% |
| vision | 333 | 0.446571248B | 893,142,496 | 0.832 | 0.786% |
| hyper-connections | 323 | 0.343023616B | 686,047,232 | 0.639 | 0.604% |
| full attention + indexer | 90 | 0.285744640B | 571,489,280 | 0.532 | 0.503% |
| shared experts | 160 | 0.125911040B | 251,822,080 | 0.235 | 0.222% |
| MTP non-expert | 29 | 0.053318400B | 106,636,800 | 0.099 | 0.094% |
| PLE projections/metadata | 9 | 0.021028899B | 42,058,008 | 0.039 | 0.037% |
| routers | 40 | 0.020971520B | 41,943,040 | 0.039 | 0.037% |

Диспропорция экстремальна: **main routed experts + PLE table = 92.73% всего payload**. Все attention, embeddings, vision, routers, hyper-connections и shared experts вместе — второстепенная часть по сравнению с этими двумя компонентами.

### 2.3 Scope mismatch в предыдущих бюджетах

Предыдущие compressed-core budgets относились к text generation core и исключали vision tower. Это не арифметическая ошибка для text-only scope, но это фундаментальный scope issue, если фраза «полная автономная модель» означает полный multimodal checkpoint.

- vision BF16 payload: **893,142,496 bytes**;
- hypothetical text-only 1-bit experts + VQ PLE budget: **9.529 GB** с GGUF-like overhead proxy;
- тот же budget + BF16 vision: **10.422 GB**, уже выше target.

Следовательно все прежние text-only budgets являются optimistic lower bounds для full checkpoint. Если vision разрешено квантовать/переобучать, нужен отдельный quality experiment; это не измерено.

MTP scope также должен быть явным: MTP compressed core добавляет **486,792,192 bytes**. Все жизнеспособные 10 GB бюджеты ниже указаны `excl MTP`, потому что включение MTP делает их ещё хуже.

## 3. Текущий compressed baseline и effective bits

Текущий IQ3_XXS/GGUF core tensor inventory, независимо сгруппированный из `core_gguf_tensor_sizes.json`:

| компонент | compressed bytes | effective bits/param |
|---|---:|---:|
| main routed experts L0–39 | 12,108,955,648 | 3.0073 |
| MTP routed experts | 452,984,832 | 4.5000 |
| token embedding | 1,017,118,720 | 16.0000 |
| lm_head | 417,177,600 | 6.5625 |
| linear attention | 645,093,888 | 5.1018 |
| full attention/indexer | 221,411,328 | 6.1989 |
| hyperconnections | 361,922,560 | 8.4408 |
| shared experts | 134,021,120 | 8.5153 |
| routers | 83,886,080 | 32.0000 |
| PLE projections | 42,106,880 | ≈16.0187 |
| non-expert text core excl MTP | 2,931,159,552 | mixed |
| total core incl MTP | 15,526,907,392 | mixed |
| total core excl MTP | 15,040,115,200 | mixed |

GGUF container/metadata overhead, зарегистрированный в предыдущем audit: **11,006,752 bytes**. В отличие от safetensors это уже около 0.11% целевого 10 GB бюджета и не может быть проигнорирован в tight scenario.

PLE physical candidates из Phase 2C:

| PLE representation | bytes | bytes/row | bits/dim | статус качества |
|---|---:|---:|---:|---|
| BF16 | 40,960,917,504 | 256 | 16.000 | reference |
| scalar2 | 5,440,121,856 | 34 | 2.125 | best confirmed-ish surrogate, но domain degradation есть |
| scalar1 | 2,880,064,512 | 18 | 1.125 | math/domain degradation |
| VQ4D4 | 2,560,057,344 | 16 | 1.000 | storage fit, quality unvalidated |

## 4. Минимально необходимые bits для experts при фиксированном остальном бюджете

Использован exact compressed non-expert text core excl MTP **2,931,159,552 bytes** и GGUF overhead **11,006,752 bytes**. Для target 10,000,000,000 bytes:

\[
b_{\rm req}=\frac{8\left(10^{10}-S_{\rm nonexpert}-S_{\rm PLE}-S_{\rm container}\right)}{32{,}212{,}254{,}720}.
\]

| фиксированный PLE | остаток на main experts, bytes | required bits/param | интерпретация |
|---|---:|---:|---|
| scalar2 | 1,617,711,840 | **0.4018** | практически невозможный post-hoc quality regime |
| scalar1 | 4,177,769,184 | **1.0376** | уже около 1 bit/param |
| VQ4D4 | 4,497,776,352 | **1.1170** | чуть выше 1 bit/param |
| PLE removed | 7,057,833,696 | **1.7528** | единственный вариант, где даже 1.5–1.75 bit experts arithmetically помогают |

Это центральное математическое ограничение. Даже идеальный 1-bit quality-preserving expert codec:

- с VQ4D4 PLE даёт **9.529 GB**, почти без slack;
- со scalar2 PLE даёт **12.409 GB**, то есть не проходит;
- не решает RAM/VRAM/SSD/compute.

### 4.1 Почему low-bit entropy не означает quality-preserving compression

Independent row-wise scalar quantization screen на sampled real weights даёт следующие tensor-level Frobenius errors. Это не optimized GPTQ и не downstream quality metric, но это independent evidence против naive low-bit arithmetic:

| component | bits fixed/row | mean entropy bits/weight | mean relative Frobenius error |
|---|---:|---:|---:|
| expert down_proj | 1 | 1.000 | 2.506 |
| expert down_proj | 2 | 1.273 | 0.633 |
| expert down_proj | 3 | 2.306 | 0.269 |
| expert down_proj | 4 | 3.369 | 0.126 |
| expert gate_up_proj | 1 | 1.000 | 3.197 |
| expert gate_up_proj | 2 | 1.147 | 0.792 |
| expert gate_up_proj | 3 | 2.104 | 0.333 |
| expert gate_up_proj | 4 | 3.158 | 0.155 |
| PLE rows | 1 | 1.000 | 1.878 |
| PLE rows | 2 | 1.479 | 0.498 |
| PLE rows | 4 | 3.632 | 0.099 |
| PLE rows | 8 | 7.660 | 0.006 |

Смысл: entropy-coded 1–2 bit representations physically возможны, но direct reconstruction error catastrophic. Поэтому нельзя считать entropy measurement доказательством качества. Любой путь к 1 bit должен включать data-dependent compensation или training.

## 5. Независимые measurements новых compression hypotheses

### 5.1 Lossless compression BF16 bytes

На 12 full expert slices общим raw объёмом 37,748,736 bytes:

| method | типичный ratio |
|---|---:|
| zlib9 contiguous BF16 | 1.254–1.257× |
| lzma6 contiguous BF16 | 1.385–1.400× |
| lzma6 split high/low byte planes | 1.449–1.453× |

PLE blocks показали почти те же ratios: lzma split byte planes около **1.446–1.447×**. Embedding/lm_head sample rows — около **1.38×** без splitting.

Даже если безосновательно экстраполировать лучший measured 1.45× на весь BF16 checkpoint, получится примерно **78 GB**, а не 10 GB. Кроме того, lossless file compression не уменьшает resident RAM/VRAM после decode и конфликтует с random access. Следовательно byte-level lossless compression — **NO-GO как решение**.

### 5.2 Joint tensor coding

Joint coding test:

| sample | raw | sum individual lzma | joint lzma | вывод |
|---|---:|---:|---:|---|
| 12 expert slices | 37,748,736 | 27,063,644 | 26,698,864 | экономия ≈1.35% |
| 5 PLE blocks | 655,360 | 474,424 | 472,560 | экономия ≈0.39% |

zlib joint compression практически не улучшает individual sum. Межтензорной byte-stream redundancy, которую можно было бы бесплатно извлечь generic joint compression, не обнаружено. Это не доказывает отсутствие functional redundancy, но закрывает cheap joint entropy-coding hypothesis.

### 5.3 PLE structural redundancy

Sample: 2,560 rows из пяти распределённых shard blocks, row width 128.

- exact duplicate rows: **0**;
- mean absolute centered pairwise cosine: **0.0710**;
- p99 absolute cosine: **0.2273**;
- max absolute cosine: **0.4560**;
- covariance rank for 90% energy: **109/128**;
- 95% energy: **118/128**;
- 99% energy: **126/128**;
- row norm coefficient of variation: **0.0779**.

Вывод: PLE rows не выглядят как low-rank или duplicate-heavy table. Простое row clustering/deduplication не имеет structural support. Это согласуется со старым negative result по low-rank/PQ: rank64 error 0.652, PQ errors 0.69–0.88.

Но usage distribution очень skewed:

- heldout 45,911 tokens produced 734,576 PLE lookups;
- touched only 442,830 rows = **0.2768%** таблицы;
- repeat fraction 39.7%;
- overlap между calibration и heldout unique rows низкий: shared rows только 14.3% heldout unique rows.

То есть generic compression структуры нет, но есть сильная frequency/importance heterogeneity. Она не является доказательством безопасного pruning: long tail всё ещё даёт большинство lookups и различается между splits.

### 5.4 Cross-layer dense weight sharing

Matched rows 256–287 `in_proj_qkv` в layers 0/1/2:

| pair | mean same-row cosine | max | mean replacement relerr |
|---|---:|---:|---:|
| L0 vs L1 | -0.00239 | 0.0486 | 1.496 |
| L0 vs L2 | -0.00292 | 0.0358 | 1.459 |
| L1 vs L2 | -0.00400 | 0.0564 | 1.389 |

Даже если это маленький row sample, он не даёт никакого сигнала для cheap cross-layer sharing. Вместе с предыдущими negative results по expert permutation/low-rank это закрывает direct weight sharing как cheap path.

### 5.5 Token embedding/lm_head tying

Matched 128 token rows начиная с row 4096:

- mean same-token cosine embedding vs lm_head: **0.0117**;
- mean direct replacement relative error of output-head rows by embedding rows: **1.150**;
- mean error после optimal per-row scalar scaling: **0.9996**;
- BF16 lossless lzma ratio только около **1.38×**.

Простое tying/weight sharing embeddings не поддержано. Это не исключает quantization или low-rank factorization, но бесплатной redundancy нет.

### 5.6 Sparse residual coding

Arithmetic break-even:

- COO-like BF16 value + uint32 index = 6 bytes/nonzero; dense BF16 = 2 bytes/weight. Без pointers/scales alignment уже нужен density < **33.3%** только чтобы не проиграть BF16 dense.
- Для сравнения с 1–2 bit compressed target sparse residual должен быть ещё на порядок реже, а base quantization error уже catastrophic или требует correction.
- Bitmap index стоит минимум 1 bit/weight до values, pointers, scales и alignment. При target около 1 bit total bitmap сам по себе исчерпывает бюджет.

Учитывая measured near-independent residuals в Agent3 и catastrophic low-bit errors, sparse residual coding не является самостоятельным путём к 10 GB. Он может быть только локальным correction layer поверх уже успешного base model.

## 6. Проверка фундаментальных ошибок предыдущих подходов

Найденные реальные проблемы:

1. **MTP scope inconsistency** — подтверждена. Здесь все budgets явно разделяют incl/excl MTP.
2. **Vision exclusion** — существенный scope issue для «полной модели»; text-only budgets optimistic для full checkpoint.
3. **Container overhead** — для safetensors negligible, для GGUF 11.0 MB; не может объяснить провал, но должен быть включён.
4. **Agent4 не реплицировал QMoE** — подтверждено forensic audit. Однако более поздний corrected route-conditioned simplified GPTQ всё равно failed quality and size, поэтому это не превращает QMoE в positive path.
5. **Качество PLE не доказано** — scalar2/scalar1/VQ не являются validated lossless replacement; storage budgets с ними являются conditional.
6. **Файл, RAM, traffic, FLOPs и latency иногда смешивались** — в данном audit они разделены.

Не найдено фундаментальной arithmetic ошибки, которая отменяет NO-GO. Наоборот, исправленный inventory усиливает вывод: experts+PLE dominate настолько, что оптимизация маленьких компонентов не может закрыть gap.

## 7. Математические ограничения 10 GB

### 7.1 Global average bit constraint

Если грубо распределить 10 GB на все 56.823B checkpoint params:

\[
b_{\rm avg}=\frac{80{,}000{,}000{,}000}{56{,}823{,}261{,}843}=1.408\text{ bit/param}.
\]

Даже без учёта metadata и разницы в sensitivity это уже ниже текущего expert effective rate 3.007 bit/param и намного ниже BF16 embeddings. Это не proof of impossibility, но показывает, что требуется не marginal improvement, а качественно иной quality-preserving representation.

### 7.2 Expert/PLE joint constraint

- Current experts + zero PLE: **15.051 GB**. Следовательно удаление PLE не спасает current expert codec.
- Perfect 1-bit experts + scalar2 PLE: **12.409 GB**. Следовательно сохранение scalar2 PLE несовместимо с target даже при невозможно хорошем 1-bit expert quality.
- Perfect 1-bit experts + VQ PLE: **9.529 GB**. Это единственный arithmetic target point, но требует одновременно двух unproven quality assumptions.

### 7.3 Runtime constraints не исчезают после compression

Текущий active compressed weight traffic около **2.292 GB/token** без attention scan/temporaries. При гипотетическом 1-bit experts routed traffic experts был бы около **125.829 MB/token**, но dense+lm_head traffic всё равно остаётся порядка 1.9–2.0 GB/token в текущей архитектуре. Поэтому:

- файл ≤10 GB не означает RAM ≤2 GiB / VRAM ≤3 GiB;
- файл ≤10 GB не означает 100 tok/s;
- streaming quantization не решает bandwidth;
- KV cache at 128K BF16 ≈2.578 GiB, q4 ≈0.703 GiB; at1M q4 ≈5.625 GiB;
- strict 2+3 GiB residency envelope incompatible с current architecture long context.

## 8. Итоговый аудит

1. **10 GB storage-only не доказан как mathematically impossible**, потому что нет информационно-теоретической нижней границы качества для этой модели.
2. **10 GB для текущей post-hoc модели практически NO-GO**: все measured cheap representations либо слишком велики, либо catastrophic quality.
3. **Единственная arithmetic щель** — одновременно: experts около 1 bit/param или ниже, PLE около 1 bit/dim или удалён/заменён, MTP исключён или столь же сжат, vision отдельно compressed, container overhead минимален.
4. Эта щель настолько узкая, что даже small metadata/scales могут её закрыть. Поэтому theoretical bits без physical file format недопустимы как evidence.
5. Даже если storage удастся, original runtime target остаётся NO-GO по memory traffic, compute, cache и KV. Сжатие файла — необходимое, но отнюдь не достаточное условие.
