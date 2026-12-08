# Phase 3 / CPU1 — новые методы сжатия и их статус

## 1. Матрица методов

| метод | новая/старая проверка | физический потенциал | качество | verdict |
|---|---|---|---|---|
| cross-layer weight sharing | новый small matched-row test + прежние permutation/low-rank NO-GO | теоретически большой | matched dense rows почти ортогональны; replacement error 1.39–1.50 | **NO-GO cheap post-hoc** |
| cross-expert shared basis/dictionary | Agent3 heldout experiments | большой только если basis generalize | heldout captured energy около random-subspace level | **NO-GO** |
| permutation/reciprocal duplication | Phase2D controlled test | до 2× при 50% duplicates | zero valid matches в 24-expert sample | **NO-GO** |
| ASIP/shared input projection | Stage A real activations | до 3–6× structural | routed validation error 50–74% уже без quantization | **NO-GO post-hoc** |
| sparse residual coding | новая arithmetic break-even проверка | только при очень низкой density | residual ранее сохранял 85–97% нормы; bitmap уже ≥1 bit/weight | **NO-GO standalone** |
| joint tensor entropy coding | новый joint-vs-individual test | measured 0.4–1.35% additional saving | lossless, но недостаточно | **NO-GO как решение** |
| lossless byte-plane coding BF16 | новый zlib/lzma test | max sample ratio ≈1.45× | lossless, но 105.8 GiB превращается лишь примерно в 73 GiB class | **NO-GO для 10 GB** |
| dictionary/product quantization experts | Agent3 + QMoE lineage | sub-1-bit storage возможен арифметически | direct/PQ errors large; route-conditioned GPTQ failed | **NO-GO tested variants; exact QMoE still untested** |
| frequency-aware PLE compression | не проверен функционально; usage trace уже измерен | потенциально 2.5–5.4 GB экономии | unknown; long tail большой и domain-shifted | **most promising untested direction** |
| zero-PLE ablation | не проверен функционально | до 2.56–5.44 GB compressed savings | unknown, potentially catastrophic | **cheap high-value experiment** |
| embedding/lm_head tying | новый matched-row test | до ~1 GB theoretical | cosine 0.0117, scaled replacement error ~1.0 | **NO-GO simple tying** |
| embedding/lm_head quantization/factorization | частично lm_head уже Q6; embedding остаётся BF16 | до ~0.5–0.8 GB дополнительной экономии | не измерено | **secondary untested component** |
| trained expert restructuring | conceptual, не measurement | единственный путь ниже post-hoc limits | requires training/fine-tuning | **INCONCLUSIVE / long-term** |
| exact published QMoE on Qwen4 | forensic protocol prepared, not executed | possible sub-1-bit arithmetic | unknown; adjacent simplified version failed | **necessary expert-side experiment, but lowered probability** |

## 2. Почему cross-layer и joint coding не дают пути

### 2.1 Cross-layer sharing

Новый independent test matched `in_proj_qkv` rows в layers 0/1/2:

- cosine около нуля;
- replacement error 1.39–1.50;
- нет even weak positive signal.

Это согласуется с прежними результатами: expert permutation duplicates отсутствуют, pairwise expert cosine около нуля, shared basis не generalize. Следовательно **не нужно повторять weight-sharing experiments без нового trained objective**.

### 2.2 Совместное кодирование тензоров

Если бы между tensors существовала большая byte-level redundancy, `compress(concat)` была бы заметно меньше `sum(compress(slice))`. Measured:

- experts lzma: 26.698864 MB joint против 27.063644 MB individual — экономия 1.35%;
- PLE lzma: 472,560 bytes joint против 474,424 individual — экономия 0.39%.

Это negligible relative to required 2–11× improvements. Generic joint compression закрыт.

## 3. Sparse residual coding — почему arithmetic не сходится

Даже в оптимистичной форме:

\[
S_{\rm sparse}\approx N_{\rm nnz}(2+4)+S_{\rm bitmap}+S_{\rm scales}+S_{\rm alignment}.
\]

COO without bitmap уже требует density <1/3 только чтобы побить dense BF16. Но target нужен не BF16, а около 1 bit/weight total. Bitmap один стоит 1 bit/weight до values. Поэтому sparse residual не может быть главным механизмом target compression. Он возможен только как маленький correction слой поверх уже успешного sub-1-bit base.

## 4. Dictionary-based compression и QMoE

Единственный реальный sub-1-bit precedent остаётся QMoE-like ternary + dictionary coding. Однако текущее доказательственное состояние изменилось после route-conditioned pilot:

| вариант | physical bits/param | качество | вывод |
|---|---:|---|---|
| direct RTN `{min,0,max}` small sample | 0.649–0.916 coded in old screen | Frobenius error 0.816–0.895 | storage-only, useless directly |
| Agent4 pseudo-QMoE | 1.52–1.69 zlib blocks | не exact QMoE; quality poor | не evidence против/pользу exact QMoE |
| corrected route-conditioned simplified GPTQ | 1.747–1.924 | mean routed error 5.7–5.9%, p99 40%+ | **quality NO-GO** |
| exact published QMoE on Qwen4 | unknown | unknown | ещё не выполнен |

Важная интерпретация: exact QMoE больше не выглядит high-probability positive experiment. Он остаётся **necessary negative-control/last expert-side experiment**, потому что только он правильно реализует routed conditional Hessians, asymmetric grid, damping, sequential compression и dictionary coding. Но близкий corrected variant уже failed, поэтому ожидаемая вероятность успеха снизилась.

## 5. PLE — наиболее важный недоисследованный компонент

### 5.1 Почему generic structural compression PLE не работает

Новый sample measurement:

- zero exact duplicates;
- high covariance rank: 109/128 для 90% energy;
- низкая row similarity: mean |cos| 0.071;
- прежний low-rank/PQ тоже давал большие errors.

Это значит: PLE нельзя сжимать как обычную redundant weight matrix. Нужно использовать **functional importance / usage frequency**, а не только геометрию rows.

### 5.2 Почему frequency-aware PLE всё же перспективен

Usage trace:

- в heldout только 0.2768% таблицы touched за 45,911 tokens;
- repeat fraction 39.7%;
- top-frequency preload даёт только около 35–36% hit rate на moderate cache;
- overlap calibration/heldout unique rows низкий.

Это одновременно хороший и плохой знак:

- хороший: таблица экстремально long-tail; большая часть rows почти never used in narrow samples;
- плохой: long tail domain-dependent и collectively important; простое pruning может сломать rare words/math/code/multilingual behavior.

Поэтому правильный метод — не naive pruning, а **usage-aware PLE surgery**:

1. измерить zero-PLE ablation;
2. построить frequency × domain × sensitivity profile;
3. hot rows хранить в high precision;
4. warm/cold rows хранить progressively lower precision;
5. rare rows заменять маленьким compositional encoder или zero/fallback только если functional impact измерен;
6. оценивать math/code/multilingual/exact-copy отдельно, не aggregate PPL.

Это ещё не проверено. Именно здесь находится biggest unexplored storage lever: **2.56–5.44 GB compressed PLE**, а не small dense tensors.

### 5.3 Возможный compositional replacement

Поскольку PLE — ngram embedding table, возможна замена row lookup на композиционную функцию от token ngram:

\[
\hat e(h)\approx g_\theta(t_{i-2},t_{i-1},t_i,head),
\]

где \(g_\theta\) намного меньше таблицы. Это уже не lossless compression, а learned replacement. Требуется training/fine-tuning и broad-domain evaluation. Это перспективнее generic row clustering, потому что использует природу ngram index, но сейчас не измерено.

## 6. Embedding/lm_head как secondary lever

Simple tying не работает: mean same-token cosine 0.0117, scaled replacement error около 1.0. Но compressed core всё ещё хранит:

- token embedding BF16: 1.017 GB;
- lm_head Q6: 0.417 GB.

Потенциал quantization/factorization/token-frequency mixed precision — порядка нескольких сотен MB, не главный путь, но значимый при slack всего 0.47 GB в nominal 1-bit/VQ budget. Следует проверять только после expert/PLE breakthrough.

## 7. Что имеет смысл проверять дальше

### Приоритет A — PLE zero/frequency ablation

Минимальный эксперимент:

1. сравнить BF16 PLE, scalar2 PLE, zero-PLE, top-frequency-only PLE на одинаковых broad-domain probes;
2. метрики: WikiText, math digits/word problems, code exactness, Russian/Polish/multilingual, exact copying, long-context retrieval;
3. отдельно измерить tokens/logits, где PLE contribution максимален;
4. output: Pareto curve storage vs quality, а не один scalar PPL.

Это дешёвый эксперимент по сравнению с обучением и напрямую проверяет 2.56–5.44 GB lever.

### Приоритет B — exact published QMoE minimal experiment

Только если цель — доказать/закрыть expert-side sub-1-bit вопрос:

1. exact routed conditional Hessians;
2. correct `{min,0,max}` grid;
3. damping 0.1, routed cap, sequential compression;
4. full 256 experts в layers 0/10/39;
5. exact physical dictionary coding and random-access metadata;
6. routed mixture quality and downstream probes.

Это не CPU experiment; требует GPU/activation capture. В текущей CPU-only Phase 3 не выполнялся.

### Приоритет C — training-aware joint redesign

Если zero-PLE или QMoE покажут partial signal, следующий разумный путь — не дальше крутить post-hoc codecs, а joint fine-tune:

- fewer/narrower experts;
- quantization-aware training;
- compositional/smaller PLE replacement;
- embedding compression;
- hybrid long-context memory.

Без training resources это остаётся paper design.

## 8. Ответ на вопрос о наиболее перспективном непроверенном методе

**Наиболее перспективный ещё не проверенный метод — usage-aware PLE surgery: zero/frequency/domain-selective PLE retention плюс compositional replacement rare rows.** Причина: generic structural redundancy в PLE не найдена, но usage heterogeneity огромна, а compressed PLE занимает 2.56–5.44 GB — это largest untested lever после experts.

Важно: это не значит, что метод вероятно сохранит качество. Это значит, что он имеет наибольший неизрасходованный information gain per experiment cost.

## 9. Какой эксперимент имеет наибольшую вероятность приблизить к 10 GB

**Наибольшую вероятность приблизить к 10 GB имеет zero-PLE / frequency-tiered PLE ablation с broad-domain quality measurement.** Он напрямую проверяет возможность освободить 2.56–5.44 GB. Но для фактического достижения target всё равно необходим expert codec около 1 bit/param; поэтому вторым обязательным этапом является exact QMoE или training-aware expert restructuring.
