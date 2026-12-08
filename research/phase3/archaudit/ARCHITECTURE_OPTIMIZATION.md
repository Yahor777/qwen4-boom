# Phase 3 — архитектурный audit экспертов Qwen4-35B-A3B

Дата: 2026-12-08. Ветка: `devin/phase3-expert-architecture-audit`.

## 0. Короткий ответ

**Подтверждённой архитектуры экспертов, которая уменьшает Qwen4-35B-A3B до ≤10 GB без существенной потери качества, нет.**

Есть только два arithmetic candidates, а не validated architectures:

1. **Uniform E128 + per-expert mixed precision, native reduced router stored in original BF16 precision**:
   - entropy/log2 ternary lower-bound + GGUF proxy: **9.948028886 GB**;
   - practical packed-5-trits/byte proxy: **9.965786782 GB**;
   - запас до 10 GB в practical packed proxy: **34.213218 MB**;
   - но first-order surrogate RMS уже **0.399410**, а layer-balanced mean-layer RMS **0.531753**; allocation патологически неравномерен: ранние слои почти полностью ternary, а layer39 полностью Q4.
2. **Uniform E160 + per-expert mixed precision, native reduced router stored in original BF16 precision**:
   - entropy/log2 ternary lower-bound + GGUF proxy: **9.953223661 GB**;
   - practical packed-5-trits/byte proxy: **9.984753832 GB**;
   - запас в practical packed proxy: **15.246168 MB**;
   - surrogate RMS **0.444908**, mean-layer RMS **0.499196**; распределение точности ровнее, но качество всё равно не доказано.

Router precision и ternary packing меняют вывод на десятки MB. В текущем GGUF routers effective FP32; в original safetensors они BF16. Ternary logical `log2(3)` является entropy lower bound, а simple random-access-friendly packing 5 trits/byte стоит 1.6 bit/weight и добавляет **17.757896 MB** для E128 allocation или **31.530171 MB** для E160 allocation. Если сохранить original 256-row router и только маскировать удалённых experts, practical packed BF16-router totals: E128 **9.986758302 GB** (margin 13.241698 MB), E160 **10.000482472 GB** (уже не fit на 0.482472 MB). При FP32 current-GGUF router storage masked variants хуже. Поэтому physical fit зависит от router shape, serializer и ternary coding. Это не drop-in готовый формат.

Вывод:

- **production / без retraining / “доказано работает”: NO-GO**;
- **GPU validation единственного arithmetic candidate: conditional GO**;
- наиболее разумный следующий candidate — не слепой uniform E128, а **per-layer expert allocation с layer-relative objective + mixed precision + measured masked-routing validation**;
- strict target 100+ tok/s остаётся невозможным независимо от storage из-за compute и memory bandwidth.

## 1. Evidence discipline

В отчёте разделяются:

- **PROVEN/MEASURED** — измерено или точно посчитано из checkpoint metadata, GGUF tensor inventory, real activation aggregates или layer-level artifacts репозитория;
- **MATH ESTIMATE** — точная арифметика при явно stated assumptions, но без end-to-end quality proof;
- **SURROGATE** — activation-weighted first-order proxy из Phase 3 CPU3, не quality measurement;
- **HYPOTHESIS** — правдоподобная идея без измерения на Qwen4;
- **BLOCKED** — невозможно честно оценить из доступных CPU artifacts.

GB — decimal gigabytes. Все totals ниже относятся к **text generation core без MTP и vision**, если не сказано обратное. Это optimistic scope: MTP добавляет **486,792,192 bytes**, BF16 vision добавляет **893,142,496 bytes**.

Детерминированные расчёты воспроизводятся через `calculate_architecture_audit.py`; outputs:

- `ARCHITECTURE_VARIANTS.csv` — exact storage/compute rows;
- `FEASIBILITY_FRONTIER.csv` — maximum expert counts по precision;
- `PER_LAYER_ALLOCATION_SUMMARY.csv` и `PER_LAYER_EXPERT_COUNTS.csv` — variable-per-layer allocations;
- `TOPK_COMPUTE_QUALITY.csv` — measured fixed-top-k compute/error tradeoff;
- `MIXED_PRECISION_TRAFFIC.csv` — routed expert bytes/token surrogate;
- `MERGING_STORAGE.csv` — storage arithmetic merging + residuals;
- `architecture_calculations.json` — machine-readable summary.

Для ternary в CSV одновременно приведены entropy/log2 lower bound и practical packed-5-trits/byte total. Packed-5 не является оптимальным entropy coding, но это простой random-access-friendly формат; оптимальный entropy coding может приблизиться к `log2(3)` ценой более сложного decode/random access. Поскольку serializer не построен, оба числа являются bounds/scenarios, а не measured file size.

## 2. Что извлечено из предыдущей работы PR #1–#8

Проверены open PR branches без merge в main:

| PR | содержание | главный вывод для architecture audit |
|---|---|---|
| #1 Agent2 forensic audit | независимая проверка feasibility выводов | arithmetic NO-GO не отменён; найдены scope issues MTP/KV, но они только ужесточают constraints |
| #2 Agent1 prior art | обзор MoE compression literature | единственный strong sub-1-bit precedent — QMoE-like line; переносимость на Qwen4 не доказана |
| #3 Agent3 representations | shared basis/dictionary/product quantization/delta clustering | weight-space cross-expert sharing не generalize; cheap clustering/merging не имеет structural support |
| #4 Phase2D architecture alternatives | strict target vs actual PC | strict target ломается по compute, memory bandwidth, SSD и KV; compression alone недостаточен |
| #5 permutation redundancy | controlled permutation/reciprocal test | zero valid matches в 24-expert sample; physical sample даже немного больше original из-за indices |
| #6 QMoE forensic | разбор Agent4 и exact QMoE methodology | exact published QMoE не проверен; прежний simplified negative не закрывает exact method, но и не даёт positive evidence |
| #7 CPU global audit | byte budget, new compression checks, ASIP/route-conditioned evidence | ASIP routed validation error 50–74%; corrected simplified route-conditioned GPTQ physical 1.747–1.924 bit/param но mean routed error 5.7–5.9%, p99 >40%; PLE — largest untested lever |
| #8 CPU expert pruning/mixed precision | aggregate imatrix + selective BF16 expert streaming | E128/E160 mixed arithmetic candidates найдены, но routing/full model не проверены; surrogate errors велики |

Базовые Phase 1–2C результаты дополнительно учтены:

- weight-space low-rank/mean expert compression — **REJECTED/NO-GO**;
- activation-aware low-rank cheap path — **NO-GO**;
- expert width 2× reduction уже даёт примерно 39–57% routed-output error, 4× — 55–73%;
- fixed reduced top-k даёт large layer-level errors;
- expert streaming/cache не решает strict SSD/RAM bandwidth target;
- current best confirmed-ish compressed text core остаётся около 20 GB class, не 10 GB.

## 3. Точная baseline decomposition

### 3.1 Routed experts

Точная форма main routed experts:

- 40 layers;
- 256 experts/layer;
- `gate_up_proj`: `[256,1024,2048]` BF16 per layer;
- `down_proj`: `[256,2048,512]` BF16 per layer;
- параметров на expert: \(1024\cdot2048+2048\cdot512=3,145,728\);
- всего main routed expert parameters: **32,212,254,720**;
- BF16 payload: **64,424,509,440 bytes**.

Router:

- 40 × `[256,2048]`;
- **20,971,520 params**;
- BF16 payload 41,943,040 bytes;
- в текущем GGUF effective router storage — FP32: **83,886,080 bytes**.

Compressed text-core accounting из CPU1 audit:

| component | bytes |
|---|---:|
| non-expert text core incl original routers, excl MTP | 2,931,159,552 |
| original routers inside it | 83,886,080 |
| non-expert text core excl routers | **2,847,273,472** |
| PLE VQ4D logical | 2,560,057,344 |
| PLE scalar2 | 5,440,121,856 |
| GGUF container overhead proxy | 11,006,752 |
| compressed MTP if included | 486,792,192 |
| BF16 vision if included | 893,142,496 |

Важно: PLE VQ4D — не validated lossless component. Compressed non-expert GGUF baseline также не является доказанным quality-preserving replacement полного BF16 checkpoint. Поэтому все 10 GB budgets являются **conditional arithmetic**, даже если байты сходятся.

### 3.2 Почему architecture reduction experts не равна compute reduction

При сохранении top-8 routing количество **active expert evaluations/token** не зависит от числа хранимых experts:

\[
40\cdot8\cdot3,145,728=1,006,632,960\ \text{MAC/token}
\]

или **2.01326592 GFLOP/token** только routed experts. Shared experts добавляют:

\[
40\cdot3,145,728=125,829,120\ \text{MAC/token}
\]

или **0.25165824 GFLOP/token**. Router при E256 — ещё **0.04194304 GFLOP/token**.

Поэтому E256→E128 **не уменьшает active expert FLOPs вообще** при неизменном top-8. Он уменьшает storage/cache working set и немного router cost. Compute уменьшается только через top-k/variable active experts или через merging, если несколько активных функций действительно заменяются одной.

## 4. E256/E160/E128 — exact comparison

### 4.1 Parameters и storage

| metric | E256 | E160 | E128 |
|---|---:|---:|---:|
| total routed expert params | 32,212,254,720 | 20,132,659,200 | 16,106,127,360 |
| params vs E256 | 100% | 62.5% | 50.0% |
| BF16 expert payload | 64.424509440 GB | 40.265318400 GB | 32.212254720 GB |
| uniform Q3 logical expert payload | 13.086228480 GB | 8.178892800 GB | 6.543114240 GB |
| mixed payload strict budget | — | 4.508671693 GB | 4.508719798 GB |
| mean count coverage retained | 100% | 82.1544% | 71.8510% |
| mean layer influence retained | 100% | 89.6769% | 82.0075% |
| min layer influence retained | 100% | 83.6852% | 74.1091% |

Count/influence rows — **MEASURED aggregate activation statistics**, но не end-to-end quality. Influence proxy построен на real imatrix counts/second moments.

### 4.2 Uniform Q3 не проходит storage

Даже aggressive uniform Q3 groupwise logical payload:

| variant | expert payload | total logical, VQ PLE/native router | total + GGUF proxy | margin |
|---|---:|---:|---:|---:|
| E256 Q3 | 13.086228480 GB | 18.577445376 GB | 18.588452128 GB | -8.588452128 GB |
| E160 Q3 | 8.178892800 GB | 13.638652416 GB | 13.649659168 GB | -3.649659168 GB |
| E128 Q3 | 6.543114240 GB | 11.992388096 GB | 12.003394848 GB | -2.003394848 GB |

Эти строки используют conservative FP32 router. BF16 router уменьшает total лишь на 31.5–41.9 MB для E224–E128 и не меняет вывод. Следовательно pruning до E128 **сам по себе недостаточен**. Нужен mixed precision около 1.8–2.24 effective bits/param и/или более радикальная architecture change.

### 4.3 Arithmetic frontier по precision

Для text-only core, VQ4D PLE, FP32 native router и GGUF-overhead proxy максимальное число experts при uniform precision:

| precision | effective bits/param | max uniform experts/layer, arithmetic |
|---|---:|---:|
| BF16 | 16.000 | 18 |
| ternary logical | 1.710 | 168 |
| IQ2-like nonuniform surrogate | 2.125 | 135 |
| Q3 affine group128 | 3.250 | 89 |
| Q4 affine group128 | 4.250 | 68 |

Это conservative FP32-router frontier, а ternary row использует entropy/log2 lower bound. При original-precision BF16 router theoretical ternary frontier увеличивается со 168 до 169 experts/layer; practical packed-5 ternary frontier — **167** experts/layer native BF16. IQ2-like frontier увеличивается со 135 до 136, Q3/Q4 integer rows не меняются. Это **MATH ESTIMATE**, не quality evidence. Оно показывает жёсткий tradeoff:

- E160 возможен только около ternary average или ниже;
- E128 позволяет немного больше высокоточных experts;
- uniform Q3 требует E89 или меньше для 10 GB;
- BF16 pruning до разумного числа experts вообще не решает задачу.

## 5. Router overhead и compatibility

### 5.1 Exact router scaling

Router storage зависит от dtype. Original safetensors используют BF16 router weights; текущий GGUF inventory показывает effective FP32 router storage. В таблице приведены оба варианта:

| experts/layer uniform | router params | BF16 bytes | FP32 bytes | router FLOPs/token |
|---:|---:|---:|---:|---:|
| 256 | 20,971,520 | 41,943,040 | 83,886,080 | 41,943,040 |
| 160 | 13,107,200 | 26,214,400 | 52,428,800 | 26,214,400 |
| 128 | 10,485,760 | 20,971,520 | 41,943,040 | 20,971,520 |

Router — малая часть storage, но в текущем tight budget эти десятки MB критичны: запас лучших candidates всего около 31–52 MB в зависимости от dtype/router mode.

### 5.2 Два режима совместимости

| mode | что означает | storage consequence | compatibility |
|---|---|---|---|
| masked original E256 router | сохранить все 256 router rows, запрещать удалённые experts маской | не даёт parameter-count savings; с BF16 storage nominal fit остаётся, с FP32 current-GGUF storage — нет | ближе к original config, но требует custom masked runtime |
| native reduced router | физически удалить rows для removed experts, изменить expert dimension/config | уменьшает router rows и даёт максимальный margin | требует architecture/config change, remapping expert ids и validation/retraining router |

Вывод: **original router shape не является абсолютным storage blocker в entropy/log2 lower bound, если router сериализован в исходной BF16 precision**. Но practical packed-5 ternary почти стирает margin: E160 masked BF16 уже выходит за 10 GB на 0.482 MB, а E128 masked BF16 оставляет только 13.242 MB. При current-GGUF FP32 router assumption masked mode не проходит. Physical feasibility зависит от конкретного serializer/runtime, который ещё не реализован. Нельзя называть fit доказанным до построения actual file.

Router quantization могла бы освободить ещё десятки MB, но router — critical component. Без per-token router validation это запрещено исходным constraint; в отчёте не используется как способ спасти budget.

## 6. Вычислительная нагрузка и bandwidth

### 6.1 Expert-count reduction при top-8

Для uniform E160 и E128 active routed expert FLOPs/token остаются теми же **2.01326592 GFLOP**. Уменьшается только router:

| variant | MoE+shared+router GFLOP/token | change vs E256 |
|---|---:|---:|
| E256 top8 | 2.306867200 | 0% |
| E160 top8 | 2.291138560 | -0.6818% |
| E128 top8 | 2.285895680 | -0.9091% |

Это **exact arithmetic** для MoE/router/shared components. Следовательно expert-count pruning — storage optimization, а не speed optimization.

### 6.2 Mixed precision active bytes/token

`MIXED_PRECISION_TRAFFIC.csv` использует practical bit packing, включая packed-5 ternary, и proportional-rerouting plug-in surrogate: удалённая routing mass redistribute пропорционально retained experts. Это не measured masked-router trace.

| candidate | routed expert bytes/token | routed traffic at 100 tok/s |
|---|---:|---:|
| uniform Q3, any stored E | 408.945 MB | 40.894 GB/s |
| E128 mixed | 293.312 MB | 29.331 GB/s |
| E160 mixed | 236.061 MB | 23.606 GB/s |

Dense non-router layer weights плюс lm_head в current compressed core дают **1.830154752 GB/token**. Router добавляет отдельно 20.971–83.886 MB/token в зависимости от expert count и runtime dtype. Поэтому для reduced candidates правильнее считать диапазон, а не просто переносить original FP32 router traffic:

| candidate | total если router runtime FP32 | total если router runtime BF16 | DDR4-3200 ceiling | RX570 ceiling |
|---|---:|---:|---:|---:|
| E128 mixed | 2.165 GB/token | 2.144 GB/token | 23.6–23.9 tok/s | **103.4–104.5 tok/s** |
| E160 mixed | 2.119 GB/token | 2.092 GB/token | 24.2–24.5 tok/s | **105.7–107.1 tok/s** |

Для сравнения current compressed baseline — около **2.292 GB/token**, то есть theoretical ceilings 22.3 tok/s DDR4 и 97.7 tok/s RX570. Это weight-only upper bounds без dequantization, attention cache, activations, PCIe/runtime overhead и без доказанного post-pruning routing distribution. Они не являются measured speed. Для strict 2-core/DDR4 envelope 100 tok/s невозможны. Для RX570 optimistic upper bound превышает 100, но запас слишком мал после overheads, поэтому practical 100+ не следует ожидать.

### 6.3 Memory residency

Даже если file size nominally проходит 10 GB, residency constraints не улучшаются до strict target:

| scenario | weights proxy | +q4 KV/indexer 128K + constant state | +q4 KV/indexer 1M + constant state |
|---|---:|---:|---:|
| E128 mixed, native BF16 router, packed-5 ternary | 9.281 GiB | **10.045 GiB** | **14.967 GiB** |
| E160 mixed, native BF16 router, packed-5 ternary | 9.299 GiB | **10.063 GiB** | **14.985 GiB** |

Здесь использованы q4 KV + BF16 indexer estimates из Phase2D: 0.703 GiB при128K и 5.625 GiB при1M, плюс около62 MiB constant linear/PLE state. Это optimistic lower bound без runtime allocator, activations, dequantization workspaces, OS, KV scales и fragmentation.

Следствия:

- strict RAM ≤2 GiB + VRAM ≤3 GiB невозможен даже для residency весов: 9.9 GB файла уже больше суммарных 5 GiB;
- strict target требует streaming from SSD, но measured/derived SSD traffic на порядки выше 100 MB/s;
- actual PC с 24GB RAM может численно держать такой text-only model и 128K q4 KV в RAM; RX570 8GB не вмещает модель целиком, поэтому нужен hybrid/offload;
- при1M cache capacity на actual PC выглядит численно возможной в RAM, но attention scan traffic остаётся независимым hard bottleneck.

## 7. Проверка номинального кандидата E128 + mixed precision

### 7.1 Storage verdict

| router mode / storage dtype | entropy/log2 total +GGUF proxy | packed-5 ternary total +GGUF proxy | practical strict margin |
|---|---:|---:|---:|
| native reduced router, BF16 | 9.948028886 GB | 9.965786782 GB | **+34.213218 MB** |
| native reduced router, FP32 | 9.969000406 GB | 9.986758302 GB | **+13.241698 MB** |
| masked original E256 router, BF16 | 9.969000406 GB | 9.986758302 GB | **+13.241698 MB** |
| masked original E256 router, FP32 | 10.010943446 GB | 10.028701342 GB | **-28.701342 MB** |

Это текст-only, без MTP/vision. Даже для самого лёгкого native-BF16 packed-5 case добавление compressed MTP даёт примерно **10.453 GB**; с MTP+BF16 vision — **11.346 GB**. Поэтому кандидат не является full-checkpoint solution.

### 7.2 Почему allocation выглядит подозрительно архитектурно

Global-energy E128 allocation:

- всего 5120 retained experts;
- precision counts: ternary 3003, IQ2-like 1032, Q3 473, Q4 612;
- средняя effective precision: **2.239505 bit/param**;
- layer0 и layer10: все 128 retained experts — ternary;
- layer39: все 128 retained experts — Q4;
- layer26: все 128 retained experts — Q4;
- Q4 полностью отсутствует в layers 0–21.

Это логично для global activation-energy objective, потому что поздние layers имеют большую energy scale. Но архитектурно это опасно: ошибка ранних layers propagates downstream и может быть важнее локальной energy share. Поэтому global-energy winner нельзя считать лучшей архитектурой без end-to-end validation.

### 7.3 Quality evidence

| metric | E128 mixed global | E160 mixed layer-relative |
|---|---:|---:|
| total squared-error surrogate | 0.159528 | 0.197943 |
| total RMS surrogate | **0.399410** | **0.444908** |
| mean-layer squared surrogate | 0.291415 | 0.250854 |
| mean-layer RMS surrogate | **0.531753** | **0.499196** |
| max-layer squared surrogate | 0.418697 | 0.326863 |

Эти числа — не logits/PPL/task quality. Но даже как first-order weight/output proxy они велики. Нет основания утверждать «без существенной потери качества».

### 7.4 Вердикт по E128+mixed

**NO-GO как доказанная рабочая архитектура.**

**Conditional GO как validation candidate**, потому что это лучший найденный nominal storage/quality tradeoff в surrogate среди tested pruning+mixed rows. Validation должна начинаться с exact masked routing и end-to-end logits/probes, а не с production implementation.

## 8. Индивидуальное количество экспертов для каждого слоя

### 8.1 Метод

Использован greedy marginal allocation по `output_influence_proxy` из real aggregate imatrix. Всего slots фиксировано, поэтому storage и router rows не меняются по сравнению с uniform тем же total.

Проверены:

- total 5120 slots = average E128;
- total 6400 slots = average E160;
- minimum 32 или 64 experts/layer;
- global-energy objective;
- layer-relative objective.

Файл `PER_LAYER_EXPERT_COUNTS.csv` содержит конкретные counts по 40 layers.

### 8.2 Главные measured/surrogate результаты

| scenario | global influence retained | mean layer retained | min layer retained | interpretation |
|---|---:|---:|---:|---|
| uniform E128 | 0.875825 | 0.820075 | 0.741091 | baseline |
| per-layer total5120 min64 layer-relative | 0.822598 | **0.826121** | **0.786890** | немного лучше uniform по layer balance при том же storage |
| per-layer total5120 min32 layer-relative | 0.817161 | **0.826675** | **0.792530** | ещё лучше min-layer surrogate, но layer36 падает до 32 |
| uniform E160 | 0.931388 | 0.896769 | 0.836852 | baseline |
| per-layer total6400 min64 layer-relative | 0.894702 | **0.902444** | **0.863122** | лучший conservative balanced candidate |
| per-layer total6400 min32 layer-relative | 0.893859 | **0.902461** | **0.848052** | чуть лучше mean, хуже min из-за layer36=56 |
| per-layer global-energy variants | до 0.983330 global | 0.728–0.802 mean | 0.301–0.488 min | путь к pathological concentration в late layers |

Важная интерпретация:

- **global-energy objective небезопасен как architecture criterion**: он направляет почти все slots в поздние high-energy layers и оставляет ранние layers на минимуме;
- **layer-relative objective выглядит более разумно**: при том же total storage он немного улучшает mean/min retained influence relative to uniform;
- improvement небольшое. Это surrogate evidence, а не доказательство качества.

### 8.3 Конкретный conservative candidate

`perlayer_total6400_min64_layer_relative`:

- total slots: 6400, как E160;
- min64/max196 experts/layer;
- mean layer influence retained **0.902444** против **0.896769** у uniform E160;
- min layer retained **0.863122** против **0.836852**;
- layer36 получает только 64 experts, layer14 — 196; полное распределение в CSV.

Это наиболее разумный architecture candidate для validation, потому что он не концентрирует всё в поздних layers и сохраняет floor в каждом layer. Но он требует variable-shaped expert tensors/router rows и, вероятно, router calibration.

**Verdict: INCONCLUSIVE/conditional GO для GPU validation; NO-GO как proven architecture.**

## 9. Expert clustering

### 9.1 Что уже доказано отрицательно

- pairwise expert weight cosine около нуля;
- shared basis captured energy на heldout experts почти random-subspace level;
- matrix dictionary atoms не переносятся на heldout experts;
- delta clustering residual сохраняет 85–97% исходной нормы;
- permutation/reciprocal exact matches не найдены;
- cross-layer matched dense rows почти ортогональны.

Следовательно weight-space clustering как cheap compression — **NO-GO**.

### 9.2 Какой clustering имел бы новый математический смысл

Не weight clustering, а **function-space clustering**:

\[
d(i,j)^2=\mathbb{E}_{x\mid r=i\text{ or }j}\left[\|F_i(x)-F_j(x)\|_2^2\right],
\]

где expectation строится по routed activation distribution. Допустимый метод должен минимизировать не Frobenius weight distance, а activation-weighted routed-output error после merge. Для этого нужны per-token activation samples/router probabilities или достаточно мощные second moments по парным экспертным outputs.

В доступных CPU artifacts есть aggregate input second moments per expert, но нет per-token expert outputs и pairwise cross-covariance. Поэтому функциональные clusters нельзя честно построить.

**Verdict: NO-GO для weight-space; BLOCKED/INCONCLUSIVE для function-space. Не повторять старый clustering.**

## 10. Expert merging

### 10.1 Почему простое merging закрыто

Простое averaging/centroid merging эквивалентно предположению, что experts почти коллинеарны. Это опровергнуто weight-space measurements. Если merged expert не совпадает с каждой исходной функцией на её routed inputs, router не может исправить ошибку: после замены обе исходные функции уже недоступны.

### 10.2 Новый математически осмысленный класс

Единственный не trivially повторяющий старый метод вариант — **activation-aware output-preserving merge with permutation alignment and low-rank residual**:

1. решить neuron permutation/alignment между gate/up rows и down columns;
2. оценить merged centroid по activation-weighted routed-output objective;
3. хранить low-rank residual \(R_i=U_iV_i\) для экспертов, где centroid error превышает threshold;
4. пересчитать router probabilities и downstream loss.

Проблема — residual storage. Exact arithmetic для rank-\(r\) residual per original expert:

\[
P_{res}(r)=r(1024+2048)+r(2048+512)=5632r\ \text{params/expert}.
\]

На 40 layers и 256 experts/layer:

| clusters/layer | residual rank | Q3 merged base + BF16 residual | total expert payload |
|---:|---:|---:|---:|
| 160 | 0 | 8.178892800 GB | 8.178892800 GB |
| 160 | 16 | 8.178892800 + 1.845493760 GB | **10.024386560 GB** |
| 160 | 32 | 8.178892800 + 3.690987520 GB | **11.869880320 GB** |
| 128 | 0 | 6.543114240 GB | 6.543114240 GB |
| 128 | 16 | 6.543114240 + 1.845493760 GB | **8.388608000 GB** |
| 128 | 32 | 6.543114240 + 3.690987520 GB | **10.234101760 GB** |

Это только expert payload, без остальных компонентов. Даже rank16 BF16 residual съедает большую часть выигрыша. Residual можно quantize, но тогда снова нужен quality proof.

**Verdict: NO-GO для production/post-hoc simple merging. INCONCLUSIVE низкоприоритетный research только с function-space alignment/residual и strict equal-byte comparison.**

## 11. Domain-aware expert allocation

Необходимые данные отсутствуют:

- aggregate imatrix не содержит domain labels;
- raw per-token router traces с domain tags отсутствуют локально;
- сохранённые domain artifacts Phase2B — это quality evaluations, а не per-domain expert routing histograms.

Поэтому нельзя честно определить, какие experts критичны для math/code/Russian/Polish/JSON/long-context. Особенно опасно удалять rare experts: frequency low не означает importance low для narrow domains.

Правильный метод:

1. capture per-token router ids/probabilities по domain-balanced corpus;
2. измерить per-domain frequency × router mass × output ablation error;
3. выделять precision/expert slots не по global frequency, а по worst-case domain criticality;
4. использовать max-min objective, а не mean-only.

**Verdict: BLOCKED. Нельзя оценить без новых traces. Не использовать aggregate imatrix как substitute.**

## 12. Перераспределение точности между экспертами

Это наиболее сильный post-hoc lever из Phase 3, потому что importance heterogeneous:

- corr(count, influence) mean0.846, но не идеален;
- top160 overlap count-vs-influence mean139.975/160;
- per-use influence p90/p10 mean4.229;
- zero-use experts нет.

Quantization diagnostics surrogate:

| precision | effective bits/param | mean relative RMS tensor surrogate |
|---|---:|---:|
| ternary | 1.710 | 0.446215 |
| IQ2-like nonuniform | 2.125 | 0.347979 |
| Q3 | 3.250 | 0.222982 |
| Q4 | 4.250 | 0.104134 |

Greedy marginal-bit allocation улучшает surrogate relative to uniform при одинаковом strict budget, но не превращает результат в quality measurement. Router/attention/shared experts/GDN не квантованы.

**Verdict: GO как обязательный component validation candidate; NO-GO standalone, потому что E256 mixed не помещается в 10 GB, а low-bit quality не доказана.**

## 13. Router и top-k optimization

### 13.1 Fixed top-k measured evidence

Layer-level direct routed-output relative errors из Phase2B:

| top-k | layer0 | layer10 | layer39 | MoE compute vs top8 | estimated full-model compute reduction |
|---:|---:|---:|---:|---:|---:|
| 8 | ≈0 | ≈0 | ≈0 | 100% | 0% |
| 6 | 0.182 | 0.328 | 0.262 | 78.18% | ~8.39% |
| 4 | 0.423 | 0.661 | 0.566 | 56.36% | ~16.78% |
| 2 | 0.859 | 1.328 | 1.163 | 34.55% | ~25.17% |
| 1 | 1.343 | 2.186 | 1.878 | 23.64% | ~29.36% |

Это **MEASURED layer-level errors**, но не end-to-end quality. Даже top6 уже недопустимо велик для architecture claim без compensation/retraining.

Уменьшение top-k:

- снижает compute и active memory traffic;
- **не снижает storage**;
- ломает output distribution при renormalized routing;
- требует retraining/distillation для любого разумного качества.

### 13.2 Router redesign

Reduced router rows экономят 21–42 MB storage против original E256 в зависимости от dtype; эти MB критичны для nominal fit. Router shape change ломает original checkpoint tensor compatibility, хотя BF16 masked mode может сохранить original row count ценой меньшего margin. Router quantization ниже BF16 нельзя использовать без validation.

**Verdict: fixed top-k reduction — NO-GO without retraining. Router shape optimization — necessary consequence of native pruning, but not a quality solution. Router quantization — BLOCKED/NO-GO until measured safe.**

## 14. Комбинации pruning + precision + PLE

При одинаковом strict expert budget Phase 3 показала:

| arm | результат |
|---|---|
| A only pruning | uniform Q3 E128 всё ещё 12.003 GB total; не fit |
| B only mixed precision | E256 minimum ternary cost 6.885 GB experts >4.509 GB budget; не fit |
| C pruning + mixed precision | E128/E160 nominally fit при VQ PLE/native router; лучший arithmetic direction |
| D pruning + PLE compression | уже включено как VQ PLE conditional assumption; scalar2 PLE делает все viable candidates не-fit |

Если заменить VQ4D PLE на scalar2 PLE, даже E128 mixed logical total становится около **12.88 GB**. Поэтому архитектура экспертов не может быть оценена независимо от PLE: **10 GB fit требует одновременно aggressive expert compression и unvalidated aggressive PLE compression.**

## 15. Архитектуры с переменным количеством активных экспертов

Variable top-k может уменьшить average compute/traffic, если router confidence высок на простых tokens. Но:

1. storage не уменьшается;
2. доступные measured fixed-k errors велики;
3. aggregate imatrix не содержит per-token probability distributions, поэтому expected savings нельзя честно рассчитать;
4. batching/cache/scheduling усложняются;
5. quality policy должна быть trained или calibrated per-domain.

Математически разумная форма — не fixed k, а probability/output-sensitive rule:

\[
k(x)=\min\left\{k:\sum_{j=1}^{k}p_j(x)\ge \tau\right\}
\]

или importance-weighted variant с cost-aware penalty. Но router probabilities normalized over top8 в старых artifacts не дают полного original distribution, а output magnitudes различаются. Поэтому даже high probability mass не гарантирует low output error.

**Verdict: INCONCLUSIVE research direction; NO-GO как текущая рабочая архитектура. Не решение storage target.**

## 16. Consolidated parameter/compute/compatibility matrix

«Фактический размер» ниже — exact logical payload плюс measured GGUF-overhead proxy, потому что replacement serializer пока не построен. Это не completed physical file. Для mixed rows используется original-precision BF16 native router как наиболее благоприятный legitimate storage mode; FP32/masked alternatives находятся в `ARCHITECTURE_VARIANTS.csv`.

| направление | exact params / structure | storage consequence | router overhead | compute change | quality evidence | retraining | compatibility |
|---|---|---|---|---|---|---|---|
| uniform E160 | 20,132,659,200 expert params | BF16 experts 40.265 GB; mixed experts 4.508672 GB; packed-5 mixed total proxy **9.984754 GB** | native router 13.107M params / 26.214 MB BF16 | active expert FLOPs unchanged; total MoE -0.682% | removal surrogate: mean layer influence loss 10.323%; mixed RMS surrogate 0.445 | likely at least router calibration; full compensation unproven | native shape change; masked BF16 possible with smaller margin |
| uniform E128 | 16,106,127,360 expert params | BF16 experts 32.212 GB; mixed experts 4.508720 GB; packed-5 mixed total proxy **9.965787 GB** | native router 10.486M params / 20.972 MB BF16 | active expert FLOPs unchanged; total MoE -0.909% | removal surrogate: mean layer influence loss 17.993%; mixed RMS surrogate 0.399 but mean-layer RMS 0.532 | likely router calibration + possibly QAT | native shape change; masked BF16 fits only with 13.242 MB packed-5 margin |
| per-layer total6400 | same total expert params as E160, nonuniformly distributed | same total slots/storage before precision reallocation; exact distribution in CSV | same total router params as E160, but variable rows/layer | active top8 FLOPs unchanged | layer-relative surrogate improves mean/min retained influence vs uniform E160 | requires variable router config; calibration likely | low: variable shapes/custom runtime |
| expert clustering C160/C128 | C merged functions per layer; exact params same as pruning to C if no residual | C128 Q3 base payload 6.543 GB experts; residual rank16 adds 1.845 GB BF16 | cluster router can shrink to C rows, or original router + mapping retained | unchanged if top8 cluster evaluations; possible reduction only if duplicate collapsed routes are merged | weight-space clustering falsified; function-space quality blocked | yes for any output-preserving variant | low/custom |
| expert merging C128+r16 | base 16,106,127,360 params + 922,746,880 residual params | Q3 base + BF16 residual expert payload **8.388608 GB**, before nonexpert/PLE | mapping/router metadata additional but small vs residual | unchanged or worse if residuals evaluated; possible reduction only with route collapse | no validated output-preserving merge; prior simple merging negative | yes | low/custom |
| domain-aware allocation | depends on selected total budget; no intrinsic param change | same as chosen E/mixed budget | may need domain classifier overhead; router itself unchanged | negligible storage/compute change unless allocation changes | blocked: no domain-labelled per-token traces | likely yes for robust worst-domain performance | unknown |
| precision redistribution E256 | 32,212,254,720 expert params | even all-ternary logical experts 6.885 GB; total does not fit 10 GB | original router dominates only tens of MB | arithmetic same; memory traffic lower, dequant overhead unknown | low-bit tensor surrogate errors large; exact quality untested | calibration/QAT likely required | high shape compatibility, but format custom |
| pruning+mixed E128/E160 | as above | only combination nominally below 10 GB | native reduced router needed for max margin | no meaningful compute reduction | best arithmetic candidate, but surrogate error large and no end-to-end validation | probably yes for quality recovery | custom serializer/runtime required |
| fixed/variable top-k | expert params/storage unchanged | zero storage reduction | router cost unchanged; active expert traffic drops ~linearly with k | top6 MoE compute 78.2%, top4 56.4%; measured full-model reduction estimates 8.4–16.8% | measured layer errors: top6 18–33%, top4 42–66% | yes for any aggressive reduction | fixed-k easy mechanically, but semantics incompatible quality-wise |
| variable active experts | expert params/storage unchanged | zero storage reduction | router unchanged; scheduling overhead unknown | token-dependent; cannot calculate honestly without per-token probabilities | no direct evidence; fixed-k bounds negative | yes/calibration required | custom runtime/policy |

## 17. GO/NO-GO matrix по всем направлениям

| # | направление | verdict | причина |
|---:|---|---|---|
| 1 | E256→E160 | **INCONCLUSIVE / conditional validation GO** | arithmetic fit только с mixed precision/native router/VQ PLE; quality surrogate велик |
| 2 | E256→E128 | **INCONCLUSIVE / conditional validation GO; production NO-GO** | лучший nominal storage candidate, но global allocation pathological и surrogate RMS 0.399–0.532 |
| 3 | per-layer expert count | **conditional GO как лучший research candidate** | layer-relative allocation улучшает surrogate balance при same storage; требует variable router/config и validation |
| 4 | expert clustering | **NO-GO weight-space; BLOCKED function-space** | weight-space sharing уже falsified; pairwise functional data отсутствуют |
| 5 | expert merging | **NO-GO simple/post-hoc; low-priority INCONCLUSIVE advanced** | residuals дороги; нет output-preserving positive evidence |
| 6 | domain-aware allocation | **BLOCKED** | нет domain-labelled per-token routing/activation data |
| 7 | precision redistribution | **GO как component; NO-GO standalone** | лучший post-hoc lever, но quality не доказана и E256 не fit |
| 8 | router/top-k optimization | **NO-GO fixed-k without retraining; router shape change required but risky** | top6 уже 18–33% layer error; storage не уменьшается |
| 9 | pruning + mixed precision | **conditional GO как единственный arithmetic path; production NO-GO** | единственная комбинация, nominally fitting 10 GB |
| 10 | variable active experts | **INCONCLUSIVE; не storage solution** | compute/traffic potential есть, evidence нет, quality risk high |

## 18. GPU validation plan

Цель — не «сжать файл», а проверить, существует ли architecture, которая реально сохраняет quality.

### Stage 0 — trace capture и frozen baseline

1. Записать per-token router logits/probabilities/top-k ids, expert inputs и expert outputs для representative layers и full 40-layer enough-sample run.
2. Corpus обязан включать math, code, JSON/tool use, Russian, Polish/multilingual, exact copying, long-context needle и general text.
3. Сохранить domain labels per token/chunk.
4. Baseline metrics: logits/KL/PPL, task exactness, routed output errors, router entropy/top-k mass, long-context retrieval.

Acceptance artifact: reproducible trace dataset и baseline metric table. Без этого нельзя валидировать pruning.

### Stage 1 — masked-routing no-training test

Candidates:

- uniform E128 global-energy;
- uniform E160 layer-relative;
- per-layer total6400 min64 layer-relative;
- optionally per-layer total5120 min64 layer-relative.

Для каждого:

1. physically mask removed experts;
2. recompute top8 among retained experts;
3. не менять веса;
4. измерить exact rerouting distribution и downstream quality.

Minimum gates перед quantization:

- mean routed-output error p50/p95 по layers;
- KL/PPL degradation на heldout domains;
- worst-domain degradation, не только mean;
- exact routing statistics: how often successor expert differs, probability mass lost, load balancing;
- long-context needle degradation.

Suggested strict gates для continuation: mean validation PPL degradation ≤1%, worst domain ≤2%, no systematic exact-copy/math collapse, p95 routed layer error ≤5%. Если candidate не проходит, quantization тем более не имеет смысла.

### Stage 2 — exact quantization validation

1. Реализовать exact bitstream/dequantization для ternary/IQ2-like/Q3/Q4 assignments, а не surrogate.
2. Проверить per-expert tensor error, routed output error и downstream quality.
3. Сравнить equal-storage alternatives:
   - uniform E128 mixed;
   - uniform E160 mixed;
   - per-layer total6400 mixed;
   - no-pruning baseline на том же calibration budget.
4. Включить physical metadata/index/alignment overhead и построить actual file size, не logical lower bound.

### Stage 3 — router/expert compensation

Только если no-training degradation measurable but bounded:

1. freeze attention/GDN/PLE/shared experts initially;
2. train/calibrate router rows and small expert output scales/adapters by distillation from original model;
3. затем при необходимости quantization-aware fine-tuning retained experts;
4. compare against training-free candidate at equal storage.

Resource model estimate, не measurement:

- forward cost approximately 6 GFLOP/token для official ~3B active params;
- 100M calibration tokens ≈ \(6\cdot10^{17}\) FLOPs forward-only; training with backward/optimizer is roughly several times higher before inefficiency;
- это уже GPU-days scale в зависимости от utilization, не маленький CPU experiment;
- full high-quality distillation likely требует substantially more tokens и является training project, не post-hoc compression.

### Stage 4 — system validation

1. Serialize actual format with random access per expert.
2. Measure load size, RSS/VRAM, dequantization overhead, PCIe/RAM traffic.
3. Measure single-stream tokens/s и batched verified tokens/s на target GPU/CPU.
4. Отдельно измерить 128K cache memory/traffic. Не экстраполировать из коротких prompts.

### Stage 5 — decision

GO дальше только если одновременно:

- actual serialized text-only size ≤10 GB with all overhead;
- worst-domain quality degradation остаётся в заранее зафиксированном gate;
- long-context quality не разваливается;
- measured throughput/memory plan имеет positive margin после overheads;
- router/attention/shared/GDN не изменены без собственного safety evidence.

## 19. Final recommendation

1. **Не implement production compression сейчас.** Ни один architecture variant не доказан.
2. **Не повторять weight-space clustering/merging/shared-basis experiments.** Они уже закрыты.
3. Первый validation candidate:
   - **per-layer total6400 min64 layer-relative + mixed precision**;
   - parallel control: **uniform E128 global-energy + mixed precision**, потому что это nominal winner Phase 3.
4. Перед quantization проверить exact masked rerouting/full model. Если masked no-training quality уже catastrophic, quantization и merging бессмысленны.
5. Параллельно highest information gain остаётся PLE ablation: без unvalidated VQ PLE expert architecture не помещается в 10 GB.
6. Если цель — действительно работающая strong local model, наиболее правдоподобный путь — **training-aware restructuring/distillation**, а не post-hoc architectural surgery. Expert pruning/mixed precision может быть частью такого training pipeline, но не доказанным self-contained solution.

**Итоговый gate: NO-GO для любой текущей архитектуры как доказанной рабочей модели; conditional GO только для staged GPU validation per-layer/pruning+mixed candidate.**
