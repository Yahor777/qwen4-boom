# Phase 2: decision gate

## Статусы гипотез

| Гипотеза | Статус | Измеренные доказательства | Качество evidence | Что может опровергнуть | Самый дешёвый следующий эксперимент |
|---|---|---|---|---|---|
| PLE можно сжать до ~5.1 GiB при малой деградации | **CONFIRMED (bounded)** | scalar Lloyd 2-bit, 34B/row; heldout PPL 7.5805 vs BF16 7.4901 (+1.21%) | средняя: end-to-end, full bounded heldout, но только WikiText и IQ3 core | code/math/multilingual/long-context degradation; sensitivity; BF16 reference difference | paired per-window bootstrap plus code/math probes |
| PLE можно сжать до 2–4 GiB | **PROMISING** | scalar Lloyd 1-bit, 2.682 GiB; heldout PPL +3.64% | средняя/слабая: end-to-end WikiText, но качество уже заметно хуже | широкие benchmarks могут показать большую потерю; 3.64% может считаться существенной | adaptive mixed bitwidth bigram/trigram/head allocation |
| Low-bit PLE decode arithmetic не bottleneck | **CONFIRMED (bounded)** | scalar C/AVX2 decode эквивалент >850k token/s | высокая для arithmetic, не для полной memory system | production layout/alignment может добавить overhead | exact prototype decode with 512B alignment |
| Exact BF16 lossless compression как путь к 10× | **REJECTED** | Phase 1 Huffman ratios 0.675–0.688 | высокая для tested tensors | специальная nonlinear exact representation, но это уже не generic lossless | не нужен |
| Weight-space low-rank/mean expert compression | **REJECTED** | Phase 1 mean error ~0.936; SVD errors high | средняя | activation/output-aware methods могут отличаться | уже проверено activation-aware ниже |
| Activation-aware low-rank expert compression | **REJECTED как cheap path** | rank128 при 31% size всё ещё 52–60% relative error на disjoint calibration halves | средняя: real activations, но bounded samples | full covariance/quality-aware factorization теоретически может помочь | только если будет новая математическая идея; иначе не тратить время |
| Frequency-only expert pruning | **INCONCLUSIVE** | top32 coverage mean 66.9%, хвост велик; sample всего 2048 tokens | слабая | больший multilingual/code corpus и output-aware pruning | measure KL/PPL after conservative pruning |
| Cooperative expert compression даёт большое преимущество | **INCONCLUSIVE** | routing locality есть, но weight/coactivation redundancy не показана | слабая/средняя | output-sensitive co-compression может опровергнуть | small controlled merge experiment on validation |
| Expert streaming + cache достаточен для 100 tok/s | **REJECTED для целевых лимитов** | даже loose oracle 1 GiB оставляет ~67.6 MiB/token misses; bandwidth-only max ~1.48 tok/s | средняя/сильная как upper bound для tested trace | почти perfect multi-step routing prediction или радикально меньшие experts | predictive router simulation на большем trace |
| Speculative/MTP решает performance target | **INCONCLUSIVE** | не измерено; не уменьшает storage/verifier traffic | отсутствует | может ускорить accepted tokens при memory-resident model, но не SSD bottleneck | measure MTP acceptance only after feasible model memory plan |
| Complete model ≤10 GB без потери capability | **REJECTED на текущих evidence** | 2-bit PLE оставляет только 4.247 GiB на core; current core 14.461 GiB | сильная как необходимое условие, не абсолютная математическая теорема | принципиально новая compression/architecture или доказанное sub-1-bit expert quality | только research breakthrough, не incremental engineering |

## Ответы на ключевые вопросы

### 1. Можно ли приблизиться к 10 GB без изменения архитектуры?

С currently measured methods — нет. Даже после 2-bit PLE total с текущим core около 19.53 GiB. Нужен core <4.25 GiB. Существующий aggressive IQ3_XXS core 14.46 GiB, а ISTA IQ2_S core всё равно около 13.4 GB. Нет доказанного пути сжать complete core ещё в 3+ раза без потери качества.

### 2. Можно ли сохранить качество при субдвухбитных экспертах?

Не доказано. Activation-aware low-rank results negative. Готовые GSQ/RCO allocations уже используют 1–3 bits местами, но routed experts остаются 11.277 GiB. Для complete target потребуется average около ~1 bit и ниже плюс dense components; evidence отсутствует.

### 3. Можно ли уменьшить N-gram до 2–4 GB без существенной деградации?

Bounded WikiText evidence: scalar 1-bit PLE занимает 2.682 GiB и увеличивает heldout PPL на 3.64%. Является ли это “существенной” деградацией — пороговое решение пользователя; это не zero-loss. 2-bit вариант безопаснее (+1.21%), но занимает 5.067 GiB, чуть выше диапазона 2–4 GB.

### 4. Есть ли функциональная избыточность, отсутствующая в сырых весах?

Для PLE — да: weight error 34% при 2-bit не приводит к пропорциональной functional degradation. Для experts такой доказанной избыточности не найдено.

### 5. Даёт ли совместная оптимизация экспертов преимущество?

Пока не измерено положительное преимущество. Routing locality помогает cache, но не является compression. Cooperative merging/pruning остаётся недоказанным.

### 6. Главный bottleneck?

Для исходной цели одновременно storage, RAM/VRAM capacity и memory/SSD bandwidth routed experts; далее compute. PLE decode/storage не главный bottleneck после compression.

### 7. Возможно ли 100 tok/s даже при идеальном кэшировании по измеренным traces?

Нет для целевого SSD/memory envelope. Даже loose oracle cache upper bounds оставляют десятки MiB miss traffic/token. При ideal multi-step prediction и memory-resident experts упор переходит к RAM bandwidth/compute, которые также не оставляют правдоподобного запаса.

### 8. Лучший измеренный/обоснованный Pareto-вариант сейчас

**IQ3_XXS GSQ-RCO core + custom scalar 2-bit PLE surrogate format**: около 19.53 GiB logical model bytes, heldout PPL 7.5805 на bounded WikiText. Это лучший quality/size candidate с end-to-end evidence, но он не удовлетворяет 10 GB и не удовлетворяет RAM 2 GiB.

Более aggressive вариант с 1-bit PLE: около 17.14 GiB, heldout PPL 7.7626. Это ближе к 20 decimal GB, но quality degradation больше.

### 9. Что необходимо для проверки именно на RX 570?

1. Vulkan-capable runtime или llama.cpp Vulkan build на target machine.
2. Реальное ограничение 2 physical CPU cores, 2 GiB RAM, 3 GiB VRAM без swap.
3. Измерение accepted tokens/s, page faults, SSD random read latency/IOPS, memory bandwidth.
4. Проверка Polaris-supported integer/FP16 paths и отсутствие NVIDIA-only assumptions.
5. Маленькая slice/model experiment перед полным runtime.

Это проверка производительности, но она не исправляет storage/quality blocker.

### 10. Стоит ли продолжать Phase 3?

**NO-GO для Phase 3, если цель остаётся одновременно complete-quality, ≤10 GB, ≤2 GiB RAM, ≤3 GiB VRAM и 100+ tokens/s.** Нет правдоподобного пути выполнить все ограничения.

Отдельно возможен условный research-only продолжение не как production Phase 3:

- broader validation low-bit PLE;
- 20 GB approximate derivative target;
- quality-aware expert pruning/quantization;
- RX570 Vulkan microbenchmarks.

Но это изменение цели должно быть явно одобрено пользователем.
