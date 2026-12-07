# Phase 2: аудит related work

## Архитектура Qwen4/PLE

Основной источник — QwenLM/Qwen4 и Hugging Face model documentation/blog. Qwen4-35B-A3B сочетает:

- Gated DeltaNet linear attention в части слоёв;
- Qwen Sparse Attention с compressed indexer и выбором ограниченного числа токенов/блоков;
- Gated Residual/Hyper-Connection-like residual streams;
- Mixture-of-Experts с 256 routed experts, 8 active experts и shared expert;
- Per-Layer N-gram Embedding (PLE): около 20.5B parameters в таблице, 16 row lookups на token.

Эти свойства являются чужой архитектурной разработкой. Наша задача — только оценить compressibility и runtime feasibility.

## GSQ и RCO

ISTA/ETH GSQ: *GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling*, arXiv:2604.18556. GSQ — scalar quantization с learned assignments/scales через Gumbel-Softmax relaxation.

RCO: `IST-DASLab/RCO`, exact combinatorial optimization для mixed-precision allocation и MoE expert pruning.

Готовые `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` — сторонние non-uniform GGUF quantizations. Их benchmark claims в этой работе **не считаются воспроизведёнными**, если явно не сказано иное. Мы используем IQ3_XXS core как практический baseline, потому что он уже загружается llama.cpp и даёт working runtime.

Важно: GGUF размеры ISTA показывают, что даже aggressive IQ2_S core занимает около 13.4 GB. Поэтому готовые low-bit cores сами по себе уже превышают целевой общий бюджет 10 GB.

## Low-bit n-gram embeddings

Ключевой прямой prior art: Stephen Chung, Wenyu Du, *Low-Bit N-Gram Embeddings for Language Models*, arXiv:2610.31646, 22 Oct 2026.

Метод статьи:

\[
\hat w_{ri}=s_r c_{q_{ri}},\qquad q_{ri}\in\{0,\ldots,2^b-1\},
\]

где каждая embedding row имеет один 16-bit scale, а компоненты хранятся как b-bit indices в shared codebook. Для width 128 при 2 bits это 272 bits/row вместо 2048 bits/row, то есть около 13.3% BF16 size. В статье сравниваются uniform, normal-quantile и Lloyd–Max codebooks, разные scale fitting rules, mixed precision для bigram/trigram tables, fine-tuning и увеличение таблиц за счёт сэкономленной памяти.

Авторы сообщают для обученных с нуля моделей сохранение примерно 97% validation-loss improvement при 3-bit tables и 80% экономии table memory; для DeepSeek-V4.1-Flash и Qwen3.8-Flash-Next — 47–55% table memory savings с perplexity increase менее 1.2% в выбранных настройках. Это внешние claims, не воспроизведение в данном репозитории.

Наш scalar Lloyd experiment не является новой идеей: это независимая проверка/адаптация уже опубликованного семейства методов к Qwen4-35B-A3B PLE.

## GGUF, llama.cpp и IQ-quants

llama.cpp/GGUF уже поддерживает:

- mmap/lazy loading больших per-layer embedding tensors;
- `--ple`/`--shard` для отдельного PLE GGUF;
- `--cpu-moe`/`--n-cpu-moe` для удержания MoE experts на CPU;
- IQ1/IQ2/IQ3/IQ4, K-quants, imatrix quantization;
- eval callback hooks, используемые `llama-imatrix` для активационной статистики.

Официальный/сторонний IQ4_NL engram shard уже существует у Unsloth. Поэтому 4-bit compressed PLE тоже не является нашей инновацией. Наша добавленная ценность — измерение точного access pattern, equal-budget tournament, custom 2-bit Lloyd surrogate quality и hardware feasibility.

## Другие compression directions

1. DFloat11 — dynamic-length float lossless compression; мотивирует entropy audit, но Phase 1 показал недостаточность exact BF16 coding для 10×.
2. Product/vector quantization, additive quantization и trellis-coded quantization могут улучшить rate-distortion, но усложняют random access/decode и не доказаны здесь end-to-end.
3. MoE expert pruning/merging активно исследуются; RCO explicitly поддерживает expert pruning. Простое удаление редких experts не считается сохранением качества.
4. Speculative decoding/MTP ускоряет accepted tokens/s, но не уменьшает model storage и не изменяет target distribution в exact mode.

## Вывод аудита

Наиболее правдоподобный compression path уже частично существует: aggressive core quantization plus low-bit PLE. Поэтому исследование должно проверять не novelty, а совместимость с жёстким бюджетом ≤10 GB, качеством и target hardware. Нельзя выдавать GSQ/RCO, llama.cpp PLE streaming или low-bit ngram codebooks за собственную инновацию.
