# QWEN4-BOOM — независимый forensic audit (Agent 2)

Дата: 2026-12-08  
Ветка: `devin/parallel-agent2-forensic`  
База: `origin/devin/phase2c-sensitivity-codec` (`eb63b08`)  
Метод: CPU-only, только metadata/JSON/CSV/исходники и маленькие safetensors headers. Полный checkpoint не скачивался и не загружался в RAM. GPU не использовался.

## Короткий verdict

**NO-GO для текущего post-hoc compression/cache/research path подтверждается как инженерное решение.**

**INCONCLUSIVE как утверждение о принципиальной невозможности цели для всех возможных представлений модели.** Доказана не невозможность цели вообще, а неуспех нескольких конкретных cheap/post-hoc методов и наличие очень жёстких необходимых условий.

Фатальной арифметической ошибки, которая отменяет вывод NO-GO, не найдено. Найдена одна существенная scope-inconsistency вокруг MTP/layer40 и несколько пробелов, из-за которых результаты нельзя называть строгим impossibility proof.

## Проверенное состояние репозитория

- реальный HEAD базы: `eb63b08` (`phase2c: add final compression and feasibility evidence`);
- `main`: `fa07a15`, не изменялся;
- рабочее дерево до audit было чистым;
- полная история веток Phase 2/2B/2C была доступна после unshallow fetch;
- все новые файлы помещены только в `research/parallel/agent2/`.

Независимый пересчёт выполнен `research/parallel/agent2/forensic_recheck.py`; raw output: `forensic_metrics.json` и `forensic_recheck_stdout.txt`.

---

# A. Размер модели и serialized accounting

## A1. Подтверждённые точные величины

Независимо загружены только index/config/headers safetensors. Проверка совпала с `results/model_inventory.json`:

- tensors: **1,466**;
- parameters: **56,823,261,843**;
- logical tensor payload: **113,646,523,896 bytes** = **105.841573 GiB**;
- overlapping tensor ranges: **0**;
- double counting по `(file, data_offsets)`: **не обнаружено**;
- dtype почти весь BF16; 3 маленьких I64 tensor не влияют на выводы;
- уникальные safetensors headers: **198,656 bytes**;
- serialized lower bound только для shard files: **113,646,722,552 bytes**, без tokenizer/config/decoder/container overhead.

Следовательно, inventory не завышает payload за счёт overlapping/shared storage и не пропускает заметный double counting. Но Phase reports в основном используют logical tensor bytes, а не полный serialized artifact size.

### Основные категории

| категория | parameters | bytes | GiB |
|---|---:|---:|---:|
| routed experts, main LM | 32.212254720B | 64,424,509,440 | 60.000 |
| PLE/ngram subsystem | 20.501487651B | 41,002,975,512 | 38.187 |
| linear attention | 1.011553920B | 2,023,107,840 | 1.884 |
| MTP dedicated | 0.858624768B | 1,717,249,536 | 1.599 |
| output head | 0.508559360B | 1,017,118,720 | 0.947 |
| token embeddings | 0.508559360B | 1,017,118,720 | 0.947 |
| vision | 0.446571248B | 893,142,496 | 0.832 |
| hyper-connections | 0.343023616B | 686,047,232 | 0.639 |
| full attention | 0.285744640B | 571,489,280 | 0.532 |
| shared experts | 0.125911040B | 251,822,080 | 0.235 |
| routers | 0.020971520B | 41,943,040 | 0.039 |

## A2. Формы expert tensors

По inventory:

- 40 × `gate_up_proj`: `[256, 1024, 2048]` BF16;
- 40 × `down_proj`: `[256, 2048, 512]` BF16.

Это соответствует `256 experts × 3 matrices × 2048 × 512` на слой. Объединение gate/up в один tensor не является double counting: `1024 = 512 gate + 512 up`.

Exact main routed parameter count:

\[
40 \times 256 \times 3 \times 2048 \times 512 = 32{,}212{,}254{,}720.
\]

Дополнительный MTP layer 40 в compressed GGUF содержит ещё:

\[
256 \times 3 \times 2048 \times 512 = 805{,}306{,}368
\]

routed parameters.

## A3. Найденная scope-inconsistency MTP/layer40

В `results/phase2/core_gguf_tensor_sizes.json` есть expert tensors не только для layers 0–39, но и для `blk.40`:

- `blk.40.ffn_gate_exps.weight`
- `blk.40.ffn_up_exps.weight`
- `blk.40.ffn_down_exps.weight`

Их суммарный размер: **452,984,832 bytes**. Весь `blk.40` занимает **486,792,192 bytes**.

При этом:

- `results/phase2c/final_decision.json:102` использует `core_routed_expert_bytes_decimal = 12,561,940,480`, то есть main experts **плюс** MTP experts;
- `results/phase2c/final_decision.json:105` делит это число на denominator main-only 32,212,254,720 и получает **3.11979 bits/param**;
- `experiments/expert_cache_simulation.py:34-40` и `experiments/phase2c_bandwidth_scalable.py:51` используют только layers `range(40)`, то есть bandwidth trace исключает layer40/MTP experts.

Это смешение трёх разных scope:

1. main-only experts: **12.108955648 GB**, **3.00729 bits/param**;
2. main+MTP experts с consistent denominator: **12.561940480 GB**, **3.04370 bits/param**;
3. reported mixed scope: **12.561940480 GB / main denominator**, **3.11979 bits/param**.

Ошибка небольшая по абсолютной величине и не отменяет NO-GO, но она противоречит требованию exact byte/bit accounting. Если MTP обязателен, его traffic тоже должен входить в bandwidth model. Если MTP не обязателен, его storage следует либо удалять из бюджета, либо явно считать optional component.

## A4. Metadata/container overhead

`results/phase2c/final_decision.json:104` указывает `core_total_file_bytes_decimal = 15,537,914,144`, тогда как сумма tensor bytes в `core_gguf_tensor_sizes.json` равна **15,526,907,392**. Разница **11,006,752 bytes** — metadata/alignment/container overhead.

Эта разница мала, но при бюджете ровно 10 GB её нельзя опускать в exact accounting. Аналогично tokenizer/config/decoder tables не включены в totals.

## A5. PLE arithmetic typo

`research/phase2/NGRAM_ANALYSIS.md:11` пишет tensor payload `40,960,917,696 bytes`. Exact multiplication даёт:

\[
160{,}003{,}584 \times 128 \times 2 = 40{,}960{,}917{,}504\ bytes.
\]

Разница всего 192 bytes; это typo, а не material error. Правильный размер table: **38.147827 GiB**, не 38.145 GiB.

---

# B. Параметры и effective bitness

## B1. Текущая compressed bitness

В compressed GGUF:

| scope | expert bytes | denominator | bits/param |
|---|---:|---:|---:|
| main-only consistent | 12.108955648 GB | 32.212254720B | **3.00729** |
| main+MTP consistent | 12.561940480 GB | 33.017561088B | **3.04370** |
| reported mixed | 12.561940480 GB | 32.212254720B | **3.11979** |

Вывод: reported 3.12 bits/param завышен примерно на 0.076–0.112 bits/param из-за mixed denominator. Это не меняет порядок задачи.

## B2. Required bitness в Phase 2C формуле

При сохранении текущего non-expert core **2.964966912 GB** и PLE candidate:

| PLE | остаток на experts | main-only denom | main+MTP denom |
|---|---:|---:|---:|
| 2.56 GB | 4.475033088 GB | **1.11139** | **1.08428** |
| 2.88 GB | 4.155033088 GB | **1.03191** | **1.00675** |

Phase 2C называет 1.03–1.11 effective bits/param. Это корректно как conditional upper range для main-only denominator, но не exact при consistent inclusion MTP. При consistent main+MTP range ближе к **1.01–1.08 bits/param**.

Более conservative Phase 2B расчёт (`research/phase2b/AUDIT.md:100-115`) фиксирует MTP expert bytes как часть non-main overhead и получает 0.919 bits/param для main experts при scalar1 PLE. Это другой accounting scenario, не прямое противоречие: в нём MTP experts не участвуют в дальнейшем compression budget.

## B3. Ошибка ли это в сторону завышения требуемой битности?

Частично да, но незначительно:

- reported current bitness завышена из-за смешения bytes main+MTP с denominator main-only;
- required bitness в consistent MTP-included scenario ниже примерно на 0.025–0.027 bits/param;
- если MTP optional/removable, budget ещё немного улучшается, но только на величину порядка 0.49 GB для всего `blk.40` до учёта зависимостей;
- главная экстремальность требования остаётся: около **1 bit/param** для routed experts против measured/current compressed 3.0–3.1 bits/param, без доказанного quality-preserving метода.

---

# C. Архитектура, вычисления и redundancy

## C1. Shared storage / aliasing

Независимая проверка safetensors offsets не нашла overlapping tensor ranges. Следовательно, в исходном checkpoint нет используемого safetensors-level aliasing/shared-storage exploit.

4KiB block dedup в Phase 1 также не нашёл полезных exact duplicate blocks в measured samples. Это не доказывает отсутствие approximate redundancy, но исключает очевидный exact-storage loophole.

## C2. Межэкспертная redundancy

Что реально проверено ранее:

- Phase 1 `expert_structure`: малая pairwise cosine similarity в sample, низкое quality low-rank approximation;
- Phase 2 activation-aware SVD: rank 64/128 errors всё ещё очень велики;
- Phase 2B width pruning/refit: severe layer-level errors;
- joint coordinate compensation: preliminary negative/overfit.

Это достаточно для rejection cheap independent low-rank/static pruning path. Это **не** достаточно для утверждения, что межэкспертной redundancy нет вообще:

- cross-expert measurement был узким (прежде всего layer 0 и small expert sample);
- cross-layer similarity почти не проверялась систематически;
- permutation/rotation/scaling-invariant equivalence не проверялась;
- vector quantization/shared codebooks между experts не проверялись полноценно;
- nonlinear functional equivalence не проверялась;
- redundancy может существовать на уровне распределения activations, а не raw weight cosine.

## C3. KV/context memory — главный пропущенный hard constraint

В config:

- 40 layers, из них 10 `full_attention`;
- `num_key_value_heads = 2`;
- `head_dim = 256`;
- BF16 bytes/component = 2.

Exact BF16 KV cache per token:

\[
10 \times 2(K,V) \times 2(heads) \times 256 \times 2 = 20{,}480\ bytes/token.
\]

Следовательно:

- 128K context: **2.62144 GB decimal** только KV;
- 1M context: **20.48 GB decimal** только KV.

Это вычисление почти отсутствует в предыдущих финальных отчётах; есть только общая фраза в `research/phase2c/RESULTS.md:151`. Даже при 128K KV одного запроса уже превышает RAM limit 2 GiB и занимает существенную часть суммарных RAM+VRAM 5 GiB до weights/runtime/workspace. На 1M ситуация категорически несовместима с local memory envelope.

Это не impossibility proof для approximate/sparse/compressed attention или architecture redesign, но это очень сильный necessary bound для exact current architecture.

## C4. Dense/output/embedding compression omission

Phase 2C бюджет условно фиксирует non-expert core 2.965 GB. Это explicit assumption, но оно оставляет неиспользованные вопросы:

- token embeddings (1.017 GB BF16 в core) и output head (0.417 GB Q6_K в core) не прошли detailed joint compression tournament;
- embeddings не tied, но возможна correlated/structured compression;
- output head читается каждый token и важен не только для storage, но и для bandwidth/compute;
- hyper-connection/linear attention compression не исследована с той же тщательностью, что PLE.

Эти компоненты не закроют весь дефицит сами по себе, но на границе 10 GB их нельзя считать negligible.

---

# D. Предыдущие эксперименты

## D1. PLE accounting и restoration

Подтверждено:

- exact row count 160,003,584;
- scalar1 logical payload 2.880064512 GB;
- scalar2 logical payload 5.440121856 GB;
- restoration hash в Phase 2C совпадает с Phase 2/2B hash.

Ограничения:

- logical bytes не всегда включают alignment/container/index metadata;
- random access при 18/34 bytes/row возможен, но alignment/padding может увеличить physical format;
- quality evidence не complete-capability proof.

## D2. Bit packing

Pack/unpack roundtrip для 1/2-bit rows покрыт tests и serialization checks. Грубой ошибки в logical byte arithmetic не найдено.

## D3. Expert width pruning / joint compensation

Negative layer-level evidence сильная для cheap methods. Но sample complexity недостаточна, чтобы закрыть training-aware/shared-correction directions. Это честно указано в `research/phase2b/JOINT_COMPRESSION.md`, поэтому ошибки нет; есть только ограничение доказательной силы.

## D4. Cache simulation и LP bounds

Реализация byte-exact LRU в `phase2c_bandwidth_scalable.py` арифметически правдоподобна:

- stream строится как token → layer → expert;
- batch dedup idealistically coalesces repeated objects;
- LRU byte accounting корректно считает misses;
- repeated second pass явно не считается новой генерацией.

Но внешняя валидность слабая:

- только 512 teacher-forced WikiText tokens;
- routing собран на compressed IQ3_XXS runtime, не original BF16;
- layers только 0–39, без MTP/layer40;
- нет long autoregressive traces 128K–1M;
- нет реального speculative decoding acceptance/rollback;
- cache 1–4 GiB hypothetical и не вычитает runtime/KV/dense memory.

Эти ограничения не завышают traffic; скорее наоборот, полная система была бы хуже. Однако они означают, что числа 29.88–89.56 MB/token являются measured scenario evidence, а не asymptotic lower bound.

## D5. Calibration/validation/heldout leakage

Явного грубого leakage не найдено:

- scalar/PQ fitting использует calibration/random fit rows;
- heldout PPL отделён;
- restoration проверялся hash;
- answer probe paired/aligned.

Но есть indirect dependence:

- activation/routing/reference получены из уже compressed IQ3_XXS core;
- router/activation calibration corpus мал и не представляет multilingual/code/tool/long-context traffic;
- sensitivity screen использует только 5 из 16 heads и 320 rows/head, из которых 192 eval rows. Для 160M-row PLE это очень маленькая выборка.

## D6. Measured vs extrapolated

Measured:

- exact tensor metadata;
- entropy/zstd/Huffman на samples;
- PPL surrogate для bounded WikiText/domain probes;
- cache simulation по captured trace;
- codec surrogate error на sampled rows;
- controlled aligned answer probe.

Extrapolated/Modeled:

- RX570 target performance;
- asymptotic long-context bandwidth;
- real autoregressive expert routing;
- complete capability preservation;
- generalization tensor surrogate improvements to downstream quality;
- production memory/allocator behavior.

---

# E. Глобальные изъяны и неиспользованные возможности

## E1. Что не является доказанным lower bound

Bandwidth numbers не являются математическим lower bound для всех алгоритмов, потому что:

1. routing locality на длинной реальной генерации неизвестна;
2. можно изменить architecture/runtime representation;
3. можно использовать training-aware compression или shared expert representations;
4. можно сжимать/переосмысливать KV/attention;
5. batching/speculation в simulation не является реальной системой, но и не исследует все возможные scheduling policies.

## E2. Нет признаков ошибки, завышающей bandwidth

Ошибки, которая искусственно завышала бы traffic, не найдено. Наоборот:

- dense weights, output head, PLE reads, KV/state, compute, latency, IOPS, allocator/PCIe не включены;
- MTP/layer40 traffic исключён из trace, хотя его bytes включены в storage accounting;
- available cache capacity завышена относительно реального free RAM/VRAM;
- ideal coalescing и offline/oracle-like assumptions во многих местах optimistic.

То есть bandwidth evidence скорее недооценивает полную системную нагрузку.

## E3. Неиспользованные возможности

Не закрытые направления:

1. systematic cross-layer expert redundancy/sketching;
2. shared codebook/vector-quantized experts;
3. permutation/rotation-aware merging;
4. training-aware quantization/pruning/distillation;
5. joint embedding/output-head compression;
6. KV compression/sparse attention/long-context redesign;
7. semantic/hash-aware PLE row modeling вместо raw index-only predictor;
8. optional/removal scope для MTP и vision, если цель text-only.

Эти возможности не имеют положительных measured results, поэтому они не меняют текущий NO-GO.

---

# Findings по категориям

## Critical errors

**Не найдено critical arithmetic/methodological error, которая отменяет NO-GO.**

## Major omissions/issues

1. **MTP/layer40 scope inconsistency** в storage/bit/bandwidth accounting.
2. **KV/context memory почти не учитывался quantitatively**, хотя exact BF16 KV уже 2.62144 GB при 128K и 20.48 GB при 1M.
3. **Bandwidth trace external validity слабая**: 512 teacher-forced WikiText tokens, compressed runtime, no MTP, no long autoregressive context.
4. **Cross-layer/nonlinear expert redundancy не проверена систематически**.
5. **Sensitivity codec evidence statistically очень маленькая и surrogate-only**.
6. **Dense embedding/output/hyperconnection compression оставлена fixed assumption**.
7. **Vision/MTP/text-only target scope не был явно зафиксирован как requirement-level decision**.

## Minor issues

1. PLE table payload в `NGRAM_ANALYSIS.md` больше exact value на 192 bytes.
2. GGUF metadata/alignment difference **11,006,752 bytes** не включён в final budget arithmetic.
3. Safetensors headers/tokenizer/config/decoder overhead не включён в checkpoint totals.
4. `lossless_zstd_78_percent` performance scenario концептуально не является executable compressed-arithmetic mode: после decompress RAM traffic частично возвращается.
5. `active embedding lookup` в performance model approximate, а не exact architecture-level decomposition.

## Confirmed necessary bounds

1. Exact checkpoint payload **113.646523896 GB**; serialized shard lower bound **113.646722552 GB**. Для ≤10 GB exact storage требуется >11.36× total reduction.
2. Main routed experts имеют **32.212254720B** parameters; MTP adds **0.805306368B**.
3. Current compressed main experts: **12.108955648 GB**; with MTP: **12.561940480 GB**.
4. Conditional expert budget при fixed nonexpert core и 2.56–2.88 GB PLE: **4.475–4.155 GB**, около **1.01–1.11 bits/param** в зависимости от denominator/scope.
5. 100 tok/s при SSD 100 MB/s требует **<1 MB total SSD traffic per accepted token**.
6. Measured/optimistic routed-expert-only scenarios остаются **29.88–89.56 MB/token** для repeated/LRU batch32 cases, но это не universal asymptotic lower bound.
7. Exact BF16 KV current architecture: **20,480 bytes/token**, **2.62144 GB at 128K**, **20.48 GB at 1M**.

## Unknowns

1. Существует ли exploitable nonlinear/cross-layer expert redundancy.
2. Можно ли training-aware compression достичь ~1 bit/param без catastrophic capability loss.
3. Реальная routing locality на long autoregressive workloads.
4. Compressed/sparse attention при 128K–1M без unacceptable quality loss.
5. Полное downstream quality низкобитных PLE/expert candidates.
6. Реальная RX570/Vulkan производительность.
7. Требуется ли vision и MTP в пользовательской цели или цель text-only.

---

# Ответы на поставленные вопросы

## 1. Доказали ли мы невозможность цели или только провал нескольких методов?

**Только провал нескольких методов плюс сильные necessary bounds.** Невозможность цели для всех возможных представлений не доказана. Доказано, что cheap/post-hoc scalar quantization, low-rank pruning, static frequency pruning, simple cache/speculation и exact lossless compression не дают решения.

## 2. Есть ли ошибка, завысившая bandwidth?

**Не найдена.** Основные omissions скорее занижают полную системную нагрузку. Но bandwidth numbers нельзя считать universal lower bound из-за короткого teacher-forced trace и unknown long-run locality.

## 3. Есть ли ошибка, завысившая требуемую битность?

**Есть небольшая accounting ошибка, но не material reversal.** Mixed MTP scope завышает current effective bits до 3.11979 вместо 3.04370 consistent main+MTP или 3.00729 main-only. Required bits меняется лишь примерно на 0.02–0.03 bits/param в consistent scenario. Необходимость экстремального ~1-bit expert representation остаётся.

## 4. Есть ли неиспользованная межэкспертная избыточность?

**Положительная избыточность не найдена, но её отсутствие не доказано.** Cheap raw-cosine/low-rank evidence negative. Систематическая cross-layer/permutation/nonlinear/vector-quant redundancy остаётся неизмеренной.

## 5. Какой один эксперимент имеет максимальную ожидаемую ценность?

**Byte-exact + sketch-based cross-layer/cross-expert redundancy audit для всех main experts.**

Минимальный дизайн:

- для каждого `(layer, expert, projection)` взять deterministic strided row samples через HTTP range requests;
- построить exact hashes маленьких блоков, scale-invariant cosine sketches и random-projection signatures;
- проверить same-layer/cross-layer nearest neighbors, duplicate/near-duplicate clusters, shared codebook gain;
- отдельно проверить permutation/rotation/scaling-invariant similarity на небольшой candidate subset;
- только после этого делать functional patching для top candidate clusters.

Почему это максимальная ценность: routed experts — главный storage и bandwidth blocker, а предыдущий negative evidence покрывает только узкий класс independent/low-rank/raw-cosine redundancy. Один positive clusterable result изменил бы research direction; сильный negative result наконец закрыл бы этот loophole.

---

# Final decision

**NO-GO** для продолжения текущего post-hoc compression series и production Phase 3.

**INCONCLUSIVE** для глобального утверждения, что исходная цель математически невозможна.

**BLOCKED** для complete-quality claim: нет достаточных measurements ни для positive candidate, ни для universal impossibility proof.
