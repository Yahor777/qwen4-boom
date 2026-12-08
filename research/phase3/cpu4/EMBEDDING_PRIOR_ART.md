# Phase 3 CPU-4: prior-art аудит embedding compression для Qwen4-35B-A3B

Дата: 2026-12-08
Ветка: `devin/phase3-prior-art-embedding`
Ограничения выполнены: CPU-only, без GPU, без скачивания полного checkpoint, `main` не изменялся.

## 0. Вывод в двух абзацах

Embedding compression **не может сама по себе** привести текущий compressed Qwen4 вариант к 10 GB: текущие compressed experts плюс non-expert core уже занимают **15.0401152 GB** до учёта любой PLE. Поэтому даже полное удаление PLE не решает задачу. Любое embedding-направление имеет смысл только как вторая половина joint-budget эксперимента, где expert side достигает примерно **1.0–1.12 bit/param**.

При наиболее оптимистичном допущении «perfect 1-bit experts» строгий PLE бюджет равен **3.042308608 GB**, то есть **19.014002886 байт/row** или **1.18837518 bit/dim**. Это не целевое качество, а чистая арифметика хранения. Поэтому метод должен быть не просто «лучше scalar quantization», а давать измеримо приемлемое качество в районе **≤1.19 bit/dim** и не материализовать полную таблицу 40.96 GB в RAM/VRAM.

## 1. Что именно проверялось

Изучены материалы проекта Phase 1–2D и PR #1–#8, включая:

- PLE/NGRAM analysis: 160,003,584 rows, row width 128, BF16 row = 256 B, итог 40.960917504 GB;
- scalar Lloyd quantization: scalar2 measured heldout PPL +1.21%, scalar1 measured +3.64%;
- PQ screen: subdim4/k256 = 32 B/row и random-row relative error 0.3249;
- global audit: текущие compressed experts = 12.108955648 GB, nonexpert excluding MTP = 2.931159552 GB;
- CPU expert pruning/mixed precision: nominal 10 GB был unvalidated NO-GO/INCONCLUSIVE, cheap top-k reduction NO-GO;
- QMoE forensic audit: exact QMoE на Qwen4 остаётся непроверенным, а не опровергнутым;
- permutation/cross-layer/shared-basis negative results: структурной бесплатной избыточности, достаточной для lossless/purely permutation compression, не найдено.

Ниже не используются пересказы вторичных обзоров как доказательства. Для ключевых методов проверялись PDF/первичный текст и, где доступен, исходный код.

## 2. Проверенные первичные источники и код

### 2.1 Код, который был фактически inspected

- `chaoyij/HuffmanEmbed`, inspected commit `8bffc9b`: Huffman lookup расширяет один categorical id в несколько embedding-row lookups; trainable table size задаётся как `max_len * num_huffman_digits + 1`, а mapping хранится в `huffman_coding_tensor` формы `num_features x max_len` как `int64` в training implementation.
- `chaoyij/LEAF`, inspected commit `9fad539`: adaptive encoding действительно использует frequency checker, separate first-time/short-head/long-tail paths и multi-hash embedding; тестовая конфигурация использует `num_hashes=10`.
- `USTC-StarTeam/MEC`, inspected commit `bf6c0b2`: VQ-VAE содержит learned encoder, несколько VQ codebooks и decoder; но CTR serving загружает `codes.npy` и `vq_layer_*_embeddings.npy`, то есть downstream model обучается потреблять quantized representation, а не восстановленный исходный embedding.
- `thomasahle/cce`, inspected commit `5b8a93c`: содержит CCE, CE, DHE, ROBE, sparse coding и TT reference implementations; это implementational evidence, но не доказательство переноса на Qwen.
- `gangwJiang/x-LightFM`, inspected commit `910c2b2`: quantization embedding хранит codebooks и индексы; используется как train-time recommendation architecture.

### 2.2 Основные публикации

- QR/compositional embedding: Shi et al., “Compositional Embeddings Using Complementary Partitions for Memory-Efficient Recommendation Systems”.
- DHE: Kang et al., “Deep Hash Embeddings for Large-Vocab Categorical Features in Recommender Systems”.
- CCE: Tsang and Ahle, “Clustering the Sketch: Dynamic Compression for Embedding Tables”.
- CAFE: Zhang et al., “CAFE: Towards Compact, Adaptive, and Fast Embedding for Large-scale Recommendation Models”.
- LEAF: Jiang et al., “Adaptive Embedding Compression for Large-scale Recommendation Models”.
- HuffmanEmbed: Jiang et al., “Using Huffman Coding for Embedding Table Compression in Deep Learning Recommendation Models” (SIGIR 2026 poster + public code).
- DCCL: Chen et al., “Learning Deep Compositional Representations for Word Embeddings”.
- AdaComp: Chen et al., “Adaptive Compression of Word Embeddings”.
- FPSCE: Tamura, Yoshinaga, Neishi, “Further Compressing Distilled Language Models via Frequency-aware Partial Sparse Coding of Embeddings”, CoNLL 2024.
- MGQE/DPQ: Kang et al., “Learning Multi-granular Quantized Embeddings for Large-Vocab Categorical Features in Recommender Systems”.
- MEC: Wang et al., popularity/contrastive quantization for memory-efficient CTR models.
- FastText.zip: Joulin et al., fastText.zip.
- LightToken: Wang et al., KDD 2023.
- CARVQ: “Corrective Adaptor for Residual Vector Quantized Embedding Compression”.
- Tensorized Embedding Layers / TensorSLM.
- ReALLM as neural matrix-decompression comparison.

## 3. Exact byte constraints

Константы воспроизводятся скриптом `embedding_budget_math.py`; JSON output: `embedding_budget_math.json`.

```text
PLE rows N                         = 160,003,584
dimension d                        = 128
BF16 bytes/row                     = 256
BF16 total                         = 40,960,917,504 bytes
nonexpert excl MTP                 = 2,931,159,552 bytes
current compressed experts         = 12,108,955,648 bytes
current experts + nonexpert        = 15,040,115,200 bytes
perfect 1-bit experts              = 4,026,531,840 bytes
strict PLE budget under 1-bit side = 3,042,308,608 bytes
strict row budget                  = 19.014002886 B/row
strict bitrate                     = 1.18837518 bit/dim
```

Следствие: любая таблица, где метод «умещается», означает только арифметическое уместить **PLE side** при ещё недоказанном perfect 1-bit expert side. Это не GO для всей модели.

## 4. Что уже провалилось в проекте и не должно повторяться

1. **Scalar quantization как основной breakthrough.** scalar2 measured quality хорош (+1.21% PPL), но 34 B/row слишком много. scalar1 арифметически почти подходит (18 B/row), но PPL уже +3.64% на small heldout; это не оставляет места для expert-side quality loss.
2. **Наивный PQ.** subdim4/k256 даёт 32 B/row и high random-row error 0.3249. Простое увеличение subvector size до 8 для 16 B/row ухудшит quantization geometry; без новой training/objective это не breakthrough.
3. **Lossless/permutation/shared-basis подходы.** В Phase 3 global audit duplicate/low-rank/permutation redundancy не дал достаточного доказанного compression.
4. **Cheap top-k expert reduction.** PR #8 показал большие ошибки; embedding method не должен маскировать expert-side NO-GO.
5. **Full-table decompression.** Любой метод, который распаковывает всю PLE в RAM/VRAM, не соответствует RAM ≤2 GiB/VRAM ≤3 GiB target.

## 5. Методы и доказательства

### 5.1 Hybrid exact + frequency-aware sparse reconstruction (FPSCE-style)

**Идея.** Частые/важные rows хранить точно; редкие rows представлять малой weighted sparse combination ближайших exact/common rows.

**Что реально измерено в публикации.** CoNLL 2024 paper compresses fine-tuned DistilBERT embeddings for GLUE/JGLUE. Она сохраняет common token embeddings и reconstructs rare token embeddings через locally linear mapping. Важно: published storage rates не были экстремальными; в таблицах embedding storage остаётся порядка 10–86% в зависимости от model/task/retention, то есть типичный real compression только **1.16x–9.85x**, не 20–50x.

**Почему это интересно для PLE.** Это единственный метод, который напрямую совпадает с проектной задачей “сжатие редких embedding rows” и не требует полного обучения большой модели для первого reconstruction screen. Можно выбрать exact tier по frequency/usage, вычислить nearest common rows и coefficients, затем заменить lookup kernel.

**Arithmetic projection, не measurement.**

Для exact fraction `f`, exact rows count `C=fN`, `k` neighbor coefficients, fp16 weights:

```text
avg row bytes ~= f*256 + (1-f)*(k*(ceil(log2 C)+16))/8 + 1/8
```

Примеры из скрипта:

```text
f=1%,  k=1:  7.26375 B/row -> 1.162 GB
f=1%,  k=2: 11.8425 B/row  -> 1.895 GB
f=1%,  k=3: 16.42125 B/row -> 2.627 GB
f=10%, k=1: 30.225 B/row   -> 4.836 GB
```

**Lookup/RAM.** Exact rows — direct lookup; rare rows требуют `k` lookups плюс weighted sum. Full table не нужно materialize. Если exact tier маленький, его можно держать в RAM/page cache; rare reconstruction всё равно читает несколько rows. Physical read amplification остаётся проблемой из-за 4 KiB pages.

**Главный риск.** Published evidence не поддерживает агрессивные `f=1%` settings. Кроме того, project ngram frequency analysis показывает weak frequency concentration: top 1% unique rows покрывает только ~19.3% accesses, а top 10% только ~38.3%. Значит, «exact frequent rows» не сохранит большинство accesses. Нужно измерять не frequency coverage, а quality-weighted reconstruction error.

### 5.2 Deep compositional coding / additive neural dictionary

**Идея.** Каждый embedding = сумма нескольких basis vectors из нескольких learned dictionaries. Это не hashing collision в чистом виде: assignments/codebooks обучаются так, чтобы composition сохранял semantics.

**Измеренные результаты DCCL.**

- IMDB: full GloVe embedding table 78 MB, accuracy 87.18; compositional coding 16×32 занимает 1.23 MB, accuracy 87.37.
- IWSLT: baseline 35 MB, BLEU 29.45; coding 64×16 занимает 2.11 MB, BLEU 29.56.
- ASPEC: baseline 274 MB, BLEU 37.93; 32×16 2.97 MB BLEU 38.10; 64×16 5.94 MB BLEU 38.89.

Это сильные measured results, но они получены при end-to-end/task training и на vocabulary embeddings, не на frozen Qwen4 PLE ngram rows.

**Arithmetic projection.**

Если `M` dictionaries, каждая с `K` full-width basis vectors, index bits per row = `M log2 K`; dictionary storage амортизируется по 160M rows:

```text
row bytes = (M log2 K + M*K*128*16/N)/8
```

Examples:

```text
M=16,K=512: 18.013 B/row -> 2.882 GB, 14.21x vs BF16
M=8,K=1024: 10.013 B/row -> 1.602 GB, 25.57x vs BF16
M=8,K=256:   8.003 B/row -> 1.281 GB, 31.99x vs BF16
```

Codebook cost почти negligible: для `M=16,K=512` это около 2.1 MB fp16. Основной artifact — codes.

**Lookup/RAM.** `M` lookups + vector additions per logical row. Для 16 PLE rows/token и `M=16` это 256 small vector lookups/token. При 100 tok/s это 25,600 vector lookups/s; если dictionaries маленькие и cache-resident, это CPU-cheap, а SSD traffic mostly codes. Это сильное преимущество перед streaming full rows.

**Главный риск.** Published training was end-to-end. Для project constraints нужен сначала post-hoc reconstruction test: fixed PLE rows -> assignments+dictionaries minimizing weighted reconstruction error. Если reconstruction error высок, end-to-end LLM fine-tune становится дорогим и вне CPU-only scope.

### 5.3 Frequency-adaptive multi-hash shared tables (LEAF/CAFE)

**Идея.** Logical embedding = sum/concat нескольких rows из small shared embedding pool. Hash assignment deterministic; frequency decides first-time/head/tail encoding. Collisions смягчаются multiple hashes.

**Измеренные результаты.**

- CAFE paper reports operation up to 10000× compression in DLRM-style recommendation training. Важная осторожность: при 10000× headline comparisons are mostly против Hash/Q-R compressed baselines; текст не доказывает losslessness относительно uncompressed model как одной простой цифрой. Paper says CAFE is closer to ideal and improves AUC over compressed baselines.
- LEAF is a later adaptive extension; code confirms separate frequency-adaptive paths.
- Эти результаты относятся к recommender training, где embeddings learning is part of the task. Это не post-hoc compression evidence.

**QR/DHE baseline evidence.** QR/complementary-partition embeddings represent an id through quotient/remainder-style complementary indices and combine several shared rows. DHE replaces one-hot lookup with dense hash encoding plus a learned network. Both are important compositional/hash baselines, but their evidence is train-time recommender evidence: embedding parameters and downstream weights adapt jointly. QR has deterministic indices and cheap lookup, yet complementary partitions impose structural collisions; DHE can reduce collisions through learned dense codes but adds decoder compute. Neither is evidence that a frozen PLE table can be post-hoc reconstructed.

**Почему это breakthrough candidate.** В отличие от Huffman, deterministic hashes не требуют per-row assignment metadata. Shared table can be tiny enough to sit in RAM/cache. Для storage-bounded inference это принципиально лучше streaming compressed codes.

**Arithmetic scenario.**

Если shared table budget 2.5 GB BF16-equivalent fp16 rows:

```text
shared rows ~= 2.5e9 / 256 = 9,765,625
collision ratio ~= 160,003,584 / 9,765,625 = 16.384 rows/shared-row
table-equivalent bytes/logical row = 15.625 B/row
```

При `num_hashes=10` deterministic indices are computed, not stored; if they had to be stored, 30 B/row index overhead alone would kill the method. Therefore only deterministic hash implementation is viable.

**Lookup/RAM.** LEAF inspected code uses multiple hash lookups; test config uses 10. For 16 PLE rows/token this becomes 160 shared-row lookups/token. At 100 tok/s, 16k lookups/s; acceptable if cache-resident, but compute/indexing overhead nonzero. RAM improves radically because shared table may fit in cache.

**Главный риск.** No evidence that frozen PLE rows can be represented by random collisions without training the rest of model. A useful first experiment is post-hoc least-squares/gradient optimization of the shared table against weighted reconstruction error. That is a new project experiment, not a replication of CAFE results.

### 5.4 Huffman compositional coding

**Идея.** Frequent features get short Huffman codes; rare features get long codes. Each digit/position maps into one of a small number of embedding tables, and final embedding is pooled/summed.

**Что подтверждено кодом.** Official/public implementation expands each feature id into a variable number of row indices through `huffman_coding_lookup`. Trainable table size is tiny (`max_len * num_huffman_digits + 1` rows per feature table), but the implementation also constructs `huffman_coding_tensor[num_features, max_len]` in `int64`.

**Critical accounting problem.** Headline compression cannot count only trainable embedding tables. For Qwen PLE, mapping 160M row ids to variable-length codes is itself large metadata. Even ideal bit-packed codes require substantial per-row bits; if assignment ordering is arbitrary, a permutation/frequency-rank mapping may dominate. The current public implementation’s int64 tensor is completely non-viable physically. Therefore the poster’s “ideal compression ratio” must not be treated as proven deployable file compression.

**Value.** The frequency-aware variable-length composition idea is still valuable, but for Qwen it needs a deterministic or compactly representable frequency-to-code assignment. Otherwise metadata kills compression.

### 5.5 CARVQ / residual vector quantization

**Что реально измерено.** CARVQ compresses LLM token embeddings using residual vector quantization plus corrective adaptor. Reported Table 1/2 values:

```text
CARVQ-4 avg bpp 3.131/3.155, mean ΔPPL +0.238
CARVQ-3 avg bpp 2.381/2.405, mean ΔPPL +0.532
CARVQ-2 avg bpp 1.631/1.655, mean ΔPPL +3.544
```

For Qwen2.5-7B the paper reports much smaller degradation at CARVQ-2 (+0.06 PPL in extracted table), but mean across models is poor. So even measured 1.655 bpp is not a general near-lossless result.

**Formula.** From the paper:

```text
compression-ratiobits = g h p / (L h 2^kappa p + g L kappa)
B_RVQ = p / compression-ratiobits
```

Equivalently, per original embedding dimension:

```text
bits/dim = L * (kappa/h + 2^kappa*p/g)
```

For `L=1,kappa=4,h=8,g=1024,p=16`:

```text
index cost   = 4/8 = 0.5 bit/dim
codebook cost = 16*16/1024 = 0.25 bit/dim
total        = 0.75 bit/dim = 12 B/row for d=128
```

This fits the strict 19.014 B/row budget arithmetically. But this L=1/no-corrective-adaptor setting was not evaluated in the paper.

**d=128 corrective adaptor arithmetic.** In CARVQ every token stores `m` fp coefficients `σ0`; the parameter count is dominated by `mV` when vocabulary/row count is large. For Qwen4 PLE (`V=160,003,584`), exact parameter-count arithmetic with the paper width `m=16` gives `B_CA = 2.00021 bit/dim`, or **32.003 B/row** including the tiny shared MLP cost. Vanilla `m=16` therefore exceeds the strict budget. Reduced widths are arithmetically cheap — `m=4` gives **8.003 B/row** and `m=2` gives **4.003 B/row** — but these reduced-width neural reconstruction settings are completely unmeasured. They should be treated as a learned-reconstruction experiment, not as validated CARVQ.

**Verdict.** CARVQ is important not as a direct implementation, but as evidence that per-group RVQ codebooks can beat naive global PQ. The promising stripped-down experiment is group-wise RVQ without CA plus frequency/usage-aware grouping.

### 5.6 MEC / MGQE / DPQ product quantization

**MEC measured memory/quality.** On Criteo/Avazu CTR tasks, MEC compressed parameter memory substantially while slightly improving AUC in reported tables:

```text
GDCN Criteo 172.86 MB AUC 0.8098 -> MEC 7.649 MB AUC 0.8102
PNN  Criteo 168.80 MB AUC 0.8099 -> MEC 3.588 MB AUC 0.8105
GDCN Avazu  107.81 MB AUC 0.7507 -> MEC 4.567 MB AUC 0.7538
PNN  Avazu  105.06 MB AUC 0.7531 -> MEC 1.817 MB AUC 0.7556
```

But inspected code shows this is not transparent post-hoc reconstruction: a VQ-VAE encoder/decoder is trained, while CTR serving uses code indices and VQ codebooks directly, and downstream model training adapts to the quantized representation.

**MGQE measured memory/quality.** MGQE paper reports model size around 20.7–27.5% of full model while matching baseline recommendation metrics. That is only around **3.6x–4.8x**, far from required embedding compression, though the multi-granularity frequency allocation idea is useful.

**Projection.** A straightforward target-fitting PQ geometry is 16 subspaces × 8 bits = 128 bits = 16 B/row = 2.560 GB. This is arithmetic only. Prior project evidence warns against assuming quality: PQ subdim4/k256 at 32 B/row already had random-row relative error 0.3249. Frequency-aware/contrastive objectives may improve task-relevant quality, but they do not erase quantization geometry.

### 5.7 AdaComp adaptive variable-length compression

**Measured results.** AdaComp reports task-dependent compression for GloVe. Example table values:

```text
AdaComp(32): SST 42.0 vs 42.1 baseline, CoNLL 92.1 vs 93.1, SNLI 77.6 vs 79.0, PTB 110.8 vs 100.3
compression ratios in the same table are task-dependent, e.g. x171/x173/x232/x105
```

These are real measured results but old word embeddings and downstream tasks. PTB degradation is material. It does not prove near-lossless LLM PLE compression.

**Projection.** A 144-bit average code is 18 B/row and 2.880 GB. This is exactly the target bitrate, but purely arithmetic. Variable length also complicates random access unless row offsets/index blocks are carefully stored.

### 5.8 LightToken low-rank + residual binary autoencoder

**Claimed measured result.** LightToken reports token embedding compression ratio 25 with nearly no GLUE/SQuAD drop, and ratio 103 with less than 6% drop. It combines rank-k SVD approximation, residual binary autoencoder/hash codes, and a compression loss.

**Accounting concern.** The paper’s extracted text does not give sufficiently transparent physical byte accounting to independently verify what exactly is counted. A 25× compression relative to fp32 corresponds to about 1.28 bit/original-dim if interpreted as bit memory; for PLE d=128 that is 20.48 B/row, slightly above strict 19.014 B/row. But this conversion is inference, not a verified artifact measurement.

**Integration concern.** Lookup is no longer a simple row read: coefficients and binary residual codes must pass through decoder/reconstruction. Decoder may be small, but for 16 PLE rows/token compute multiplies. The method is promising conceptually but lower priority because reproducibility/code/accounting are weaker.

### 5.9 CCE clustered compositional embeddings

**Measured/claimed compression.** CCE reports 8,500× embedding compression on Criteo Kaggle when training up to 10 epochs to reach baseline BCE. One-epoch figures are lower and partly extrapolated: 212× for CCE Kaggle, 101× for Criteo TB. The authors explicitly discuss extrapolation and a discrepancy in compression-rate measurement.

**Critical limitation.** This is dynamic training-time compression for recommendation systems. It does not compress an existing frozen embedding table post-hoc. The paper also warns that index/pointer storage can become significant or even net-neutral if IDs and indices are both large. For PLE, row-to-cluster mapping must be counted.

### 5.10 Tensorized embeddings / TensorSLM

**Measured cautionary evidence.** TensorSLM reports theoretical embedding compression 39–65×, but quality comparable to baseline only around ~2× compression; high compression causes large degradation. Tensorized row reconstruction also adds runtime compute; a TensorSLM-like measurement reports about 0.33–0.364 ms/token reconstruction overhead. For PLE there are 16 rows/token, so naive per-row reconstruction could consume a large fraction of a CPU core at 100 tok/s.

**Use in this project.** Not a breakthrough direction. It is a negative control against trusting theoretical compression ratios.

### 5.11 ReALLM / neural matrix decompression

ReALLM-style neural compression can report large matrix compression, but inference typically reconstructs/decompresses matrices rather than providing small random-access row lookup. For PLE this violates the core requirement unless a row-wise decoder with bounded compute/memory is designed. It is not a top-10 candidate.

## 6. Cross-cutting implementation constraints

### 6.1 Bytes/token is not bytes/read

PLE uses 16 rows/token. Logical compressed bytes/token are `16 * bytes/row`:

```text
256 B/row BF16  -> 4096 logical B/token
34 B/row scalar2 -> 544 logical B/token
18 B/row target-ish -> 288 logical B/token
16 B/row -> 256 logical B/token
```

But physical SSD/page-cache traffic is not proportional for small rows because random reads amplify to filesystem pages. Compression still helps cache density, but must not be claimed as equal reduction in SSD bytes read.

### 6.2 RAM/VRAM

CPU-only target means VRAM is irrelevant/zero, but RAM ≤2 GiB is strict. Even scalar1 PLE at 2.88 GB cannot be fully resident together with the rest of the runtime. Therefore streaming/offload remains necessary unless the representation becomes radically smaller and cacheable. This favors compositional/hash/shared-table methods over merely smaller per-row encodings.

### 6.3 Random-access speed evidence

Published random-access measurements are sparse; most papers report memory/quality, not row-level lookup latency.

- FPSCE reports 142 ms to recover rare-token embeddings for a JCoLA validation set versus 3010 ms original model inference time, described as `<5%` overhead. This is task-level evidence, not per-row latency.
- Prior project microbenchmark: scalar2 decode cost about 0.572 ns/component in cache-friendly decode, equivalent to hundreds of thousands logical tokens/s for 16-row PLE lookup, but this does **not** remove random page-read amplification.
- CARVQ lookup is algorithmically cheap (`L` centroid lookups plus optional MLP), but the paper does not provide enough row-level latency data to claim a measured speed.
- DCCL/additive dictionaries and multi-hash tables increase the number of vector lookups per logical row, but their tables can be cache-resident; therefore CPU work rises while SSD traffic may fall. Net speed must be measured, not inferred.

### 6.4 Training requirement

Three different levels must not be conflated:

1. **Post-hoc reconstruction training**: train codebooks/dictionaries to reconstruct frozen PLE rows; cheap enough to prototype.
2. **Small model fine-tune**: adapt surrounding weights or PLE-consuming components; more expensive, possibly against original spirit.
3. **Full model training/retraining**: most recommender papers assume this; not acceptable as proof for this project.

## 7. TOP-10 ranking

Ranking below is **not** sorted by headline published compression. It is sorted by expected value of a Qwen4/PLE experiment under this project's constraints: post-hoc feasibility, physical byte accounting, random access, RAM behavior, and probability of preserving quality. Machine-readable table: `TOP10_COMPARISON.csv`.

1. Hybrid exact + frequency-aware sparse reconstruction.
2. Additive neural dictionary / deep compositional coding.
3. Frequency-adaptive multi-hash shared tables.
4. Group-wise residual VQ without corrective adaptor.
5. Huffman compositional frequency coding.
6. Multi-granularity/frequency-aware PQ.
7. Adaptive variable-length coding.
8. Low-rank + residual binary reconstruction.
9. Clustered compositional embeddings.
10. Tensorized/TT embedding replacement.

## 8. Selected three directions

### Direction A — usage-aware hybrid exact+sparse PLE surgery

**Why:** most directly targets rare-row compression, can be post-hoc, preserves exact rows where needed, and directly tests whether PLE rows are locally reconstructible.

**First experiment:** build frequency/usage-weighted row sampler; choose exact tiers `f ∈ {0.1%,1%,10%}`; fit nearest-common-row sparse coefficients `k ∈ {1,2,3}`; measure weighted row reconstruction error and end-to-end PPL on calibration/validation/heldout. Count exact rows, ids, coefficients, type bitmap, alignment.

**Kill criterion:** if `k=3,f=1%` reconstruction materially worsens heldout PPL beyond scalar1 at same/lower bytes, direction is dead.

### Direction B — additive neural dictionary coding / DCCL-CARVQ hybrid

**Why:** strongest measured NLP evidence among compositional methods; tiny dictionaries solve RAM/cache problem; direct arithmetic fits strict target.

**First experiment:** train post-hoc additive dictionaries and discrete assignments for PLE rows under `M=8/16`, `K=256/512/1024`; compare weighted reconstruction error against scalar1/scalar2/PQ at equal bytes. Add group-wise residual quantization as a second arm if plain DCCL underfits.

**Kill criterion:** no reconstruction/PPL improvement over scalar1 at equal byte budget, or end-to-end quality requires full model retraining.

### Direction C — deterministic frequency-adaptive multi-hash shared-table representation

**Why:** highest breakthrough potential: representation can be small enough to be RAM-resident, deterministic hashes avoid per-row metadata, and frequency-adaptive multi-hash composition is fundamentally different from scalar quantization.

**First experiment:** choose shared-table budgets `{1.0,1.5,2.5 GB}` equivalent rows, `num_hashes ∈ {4,8,10}`; optimize shared table post-hoc to reconstruct weighted PLE rows; measure collision-induced irreducible error, reconstruction error, lookup cost and end-to-end PPL. Compare with Direction B at same total artifact bytes.

**Kill criterion:** reconstruction error remains high because random collisions dominate, or small fine-tuning cannot recover quality without full retraining.

## 9. Primary-source links used

- [DCCL / deep compositional code learning](https://arxiv.org/abs/1711.01068)
- [Adaptive Compression of Word Embeddings](https://aclanthology.org/2020.acl-main.364/)
- [Frequency-aware Partial Sparse Coding](https://aclanthology.org/2024.conll-1.29/)
- [CARVQ](https://arxiv.org/abs/2510.12721) / [ACL version](https://aclanthology.org/2025.findings-emnlp.1009/)
- [QR/complementary partitions](https://arxiv.org/abs/1909.02107)
- [DHE](https://arxiv.org/abs/2010.10784)
- [MGQE/DPQ](https://arxiv.org/abs/2002.08530)
- [CCE](https://arxiv.org/abs/2210.05974) and [implementation](https://github.com/thomasahle/cce)
- [CAFE](https://arxiv.org/abs/2312.03256)
- [fastText.zip](https://arxiv.org/abs/1612.03651)
- [LightToken DOI](https://doi.org/10.1145/3580305.3599416)
- [HuffmanEmbed implementation](https://github.com/chaoyij/HuffmanEmbed)
- [LEAF implementation](https://github.com/chaoyij/LEAF)
- [MEC implementation](https://github.com/USTC-StarTeam/MEC)

## 10. Final assessment

There is a real untried methodological gap in the project: previous PLE work mostly compressed each row independently (scalar/PQ), while the strongest literature directions exploit **composition, frequency-aware allocation, and reconstruction from shared structure**. That is a genuine potential breakthrough. However no publication found provides direct evidence that a frozen 160M-row, 128-dim ngram PLE table can be compressed to ≤1.19 bit/dim with near-lossless LLM quality. The next step must be a small controlled reconstruction+PPL experiment, not a full compression build.
