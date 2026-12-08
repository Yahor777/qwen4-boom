# Agent 1 shortlist: максимум три направления

Дата: 2026-12-08.

**Ни одно направление не подтверждено как достигающее исходной цели.** Ниже — только research shortlist, а не рекомендация начинать production implementation.

## 1. QMoE-style activation-aware ternary + entropy/dictionary coding

**Почему выбрано.** Это единственный найденный метод с первичным доказательством sub-1-bit MoE: SwitchTransformer-c2048 сжат до 0.807 bit/param с ростом C4 loss только 1.18→1.26. Наш независимый screening на sampled Qwen4 experts показывает, что row-wise ternary grid действительно даёт достаточно низкую entropy для coded rate около 0.649–0.916 bit/weight.

**Что подтверждено.** Сама хранимость sub-1-bit MoE на одной большой Switch архитектуре; высокая zero fraction и dictionary compressibility на малых образцах Qwen4.

**Что не подтверждено.** Функциональное качество Qwen4 после ternary quantization; перенос с top-1 Switch на top-8/256 Qwen4; CPU/RX570 decode; memory layout; long context.

**Break-even condition.** Направление имеет смысл только если одновременно:

1. activation-aware ternary compression даёт acceptable task/perplexity degradation на representative Qwen4 layers;
2. achieved effective expert bits ≤0.84–0.92 bit/param including scales/indexes/metadata;
3. compressed experts исполняются fused, без materializing BF16 experts в RAM/VRAM;
4. hot non-expert core + compressed experts + KV/state/runtime умещаются в 2 GiB RAM + 3 GiB VRAM;
5. decode kernel на RX570/CPU не съедает выигрыш и приближается к 100 tok/s.

**Точный минимальный эксперимент.**

1. Взять 1–2 реальных MoE layers, например L0 и L20, и по 4 representative experts на layer по activation frequency/sensitivity.
2. Собрать или переиспользовать activation covariance/Hessian только для этих experts; не нужен полный checkpoint download.
3. Сравнить на одних и тех же calibration tokens:
   - BF16 expert output;
   - row-wise ternary RTN;
   - GPTQ/QMoE-style ternary;
   - optionally 2-bit GPTQ as sanity upper bound.
4. Метрики: relative output MSE, cosine output error, KL/impact на routed mixture для synthetic/router-selected tokens, entropy/zero fraction, achieved dictionary bits including row scales and row offsets.
5. Stop rule: если GPTQ-ternary output error остаётся порядка direct RTN или routing mixture качество резко деградирует уже на одном layer, направление закрыть.

**Оценка.** INCONCLUSIVE как research direction; NO-GO как production evidence.

---

## 2. SLBF/RESCODE-style shared-basis reconstruction как multiplicative pre-compression

**Почему выбрано.** SLBF — лучшее quality-preserving evidence на архитектурно близкой Qwen3-30B-A3B: 24% total parameter reduction почти без потери average score, 36% с умеренной потерей. RESCODE показывает, что cluster-wise residuals лучше naive shared base. Оба сохраняют routing/expert identities лучше, чем pruning/merging.

**Что подтверждено.** Совместные базы могут сохранять качество при moderate compression. Для Qwen3-30B evidence особенно релевантно.

**Что не подтверждено.** 5–20× compression; совместимость факторов с ternary/entropy coding; выгода после quantization overhead; низкоуровневый runtime.

**Break-even condition.**

1. Cross-expert shared-basis reconstruction должен уменьшить routed expert parameters минимум в 2–4× при почти negligible output degradation.
2. После этого factors/codes должны квантоваться до effective ≤0.84–0.92 bit per **original** routed parameter, включая bases, adapters, mixing coefficients, indices и scales.
3. Runtime не должен материализовать full expert matrices; иначе resident memory advantage теряется.

**Точный минимальный эксперимент.**

1. На одном MoE layer Qwen4 построить SLBF-like reconstruction для всех 256 experts одной projection или небольшого subset.
2. Сравнить compression ratios 2×, 4×, 8× по expert weights: relative weight error и routed output error на real calibration activations.
3. Для лучшего 2×/4× варианта дополнительно применить ternary quantization к факторам и измерить compounded output error.
4. Если уже 2× даёт заметный output drift больший, чем published SLBF на Qwen3, или факторы не сжимаются ниже 2 bit/original-param, направление закрыть.

**Оценка.** INCONCLUSIVE как multiplier; недостаточно само по себе.

---

## 3. PuzzleMoE/TileQ-style hardware-aware merging + low-bit execution

**Почему выбрано.** PuzzleMoE имеет самый сильный evidence merging на Qwen3-30B-A3B и практический Triton kernel. TileQ показывает, как shared low-rank quantization может быть hardware-efficient и почти сохраняет 3-bit quality. Это направление важно не потому, что достигает 10 GB, а потому что без fused/runtime-aware execution даже хороший compressed format не даст 100 tok/s.

**Что подтверждено.** 50% merging с малым quality loss; 4.8× при комбинировании с quantization на Mixtral/DeepSeek; Qwen3 support в официальном PuzzleMoE repo; TileQ 3-bit near-baseline, 2-bit degraded.

**Что не подтверждено.** 10–20× compression; качество на Qwen4; RX570/CPU kernels; decode с mixed compressed formats.

**Break-even condition.**

1. Structural merging/pruning должен дать минимум 4× по routed experts без сильной потери, что вдвое выше лучших подтверждённых PuzzleMoE режимов.
2. Затем weights должны сохранять качество при ≤4 effective bits/param, чтобы total достиг ≥16× before entropy coding; для настоящей цели потребуется ещё entropy coding или ещё больше structural reduction.
3. Fused kernel должен работать на RX570/CPU и не требовать CUDA/Tensor Core/Triton features, которых нет на целевой платформе.

**Точный минимальный эксперимент.**

1. Применить PuzzleMoE-style pairwise/elementwise merging к одному Qwen4 MoE layer с 50% и 75% merge ratios.
2. Измерить output MSE/KL на real activations, не только weight error.
3. Квантовать merged result в 3-bit и 2-bit TileQ-like формат, повторно измерить.
4. Оценить exact storage including masks/signs/scales/indices и сделать маленький CPU kernel microbenchmark для decode LUT/ternary path.
5. Если 75% merging или 2-bit quantization ломают output уже на одном layer, production direction закрыть.

**Оценка.** INCONCLUSIVE/слабое. Это скорее инженерное направление для ускорения, чем путь к 10 GB.

---

## Что сознательно не вошло в shortlist

- **AQLM/GPTVQ/QuIP# alone** — хорошие 2-bit quantizers, но 2-bit уже выше нужного бюджета и качество деградирует.
- **MoE-SVD/D2-MoE/PARSER/ResMoE alone** — compression ratios слишком малы или качество при агрессивных ratios плохое.
- **TD-MoE/tensor decomposition** — конфликтующие результаты; независимая репликация negative на Qwen3-30B.
- **Hyper-Compression/implicit weights** — нет evidence sub-1-bit MoE и нет убедительной decode semantics для repeated autoregressive inference.
- **Entropy coding alone (MINE/ANS/Huffman)** — lossless coding не исправляет quantization quality и не даёт нужной битности на BF16/3–4-bit весах.

## Краткое резюме для GPU-агента

Самый дешёвый decisive experiment — **не полный pipeline**, а small-layer activation-aware QMoE test на реальных активациях Qwen4. Если ternary GPTQ не восстанавливает функциональный output одного-двух representative MoE layers, весь sub-1-bit путь закрыт. Если восстанавливает, следующий узкий вопрос — fused decode и resident memory, а не SSD streaming. Не начинай с полной компрессии 60 GiB experts: сначала нужны Hessians/outputs для нескольких experts и exact bit accounting.
