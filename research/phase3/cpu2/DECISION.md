# Phase 3 CPU2 DECISION

## Verdict

**Нюансированный verdict: для codec-only вопроса — conditional YES; для исходного RAM <= 2 GiB target — NO-GO.**

- Если «сохранить качество» означает statistically indistinguishable или почти нулевой KL, ответ **нет**: даже лучший measured codec сохраняет хвосты distribution change.
- Если допустим инженерный уровень изменения около mean KLD 0.03–0.05 nats/token и RMS token-probability change несколько процентов, ответ **да**: scalar affine row4 уменьшает PLE в 3.76x с direct fixed-offset random access, а lossless bounded-block zstd variant — примерно в 4.01x с тем же decoded output.
- Для исходного бюджета RAM <= 2 GiB ответ всё равно **нет**: quality-preserving область начинается около 64–68 bytes/row, а бюджет допускает только 13.4 bytes/row на всю PLE table.

## Zero-PLE, deletion/retention и compositional replacement

Полный Pareto frontier вынесен в `PLE_PARETO.md`. Ключевой результат новых controlled end-to-end experiments: удаление rows не является конкурентоспособным способом уменьшения PLE. Даже exact BF16 retention 50% таблицы занимает около 19.09 GiB и даёт mean KLD 0.135 nats/token на math, 0.190 на Russian и 0.103 на English. Uniform scalar4 занимает почти вдвое меньше — 10.13 GiB fixed-layout или 9.51 GiB bounded zstd projection — и одновременно даёт намного меньший KLD: 0.018/0.038/0.034 на тех же доменах. Поэтому retention-dominated точки лежат строго хуже Pareto frontier.

Frequency/domain sparse retention ещё хуже: calibration union exact retention примерно 17.9 MiB физического sparse storage разрушает math (KLD около 1.510), Russian (около 3.555) и English (около 2.047 для english-plus union), потому что большинство heldout n-gram rows не встречались в calibration. Frequency-tiered `exact recurrent + scalar4 singleton + zero unseen` даёт math KLD около 1.496, Russian 3.505 и English 2.820. Это NO-GO для general-purpose quality. Structured JSON является исключением только потому, что PLE для этого узкого домена слабо влияет на logits: даже zero-PLE там имеет KLD 0.107, а retention/tiered variants — 0.002.

Domain-aware same-domain retention не решает проблему даже при exact BF16 rows:

| retained calibration domain | same-domain heldout KLD | interpretation |
|---|---:|---|
| math | 1.495 | rare math n-grams не покрыты |
| Python | 0.934 | degradation остаётся большим |
| JavaScript | 0.871 | лучше других natural domains, но намного хуже scalar4 0.022 |
| Polish | 3.014 | catastrophic |
| Russian | 3.485 | catastrophic |
| English WikiText-2 | 2.092 | catastrophic |
| structured JSON | 0.003 | узкий repetitive domain; не generalizes |

Причина структурная: только 13.45% heldout unique rows встречаются в calibration, а 84.17% heldout unique rows — singleton. Domain identity сама по себе не задаёт reusable cluster rows: русский/польский/математический heldout почти полностью состоит из новых n-gram contexts. Поэтому нельзя удалять «холодные» rows без потери редких языковых, математических и программных паттернов.

Compositional replacement редких rows через compressed token embeddings + ridge/ELM не проходит quality gate. У head-aware linear ridge unseen-context relative L2 равен 1.027 для bigram и 1.131 для trigram, то есть хуже simple mean predictor, хотя seen-context error снижается до 0.589/0.584. Это указывает на memorization calibration pairs без compositional generalization. Head-aware end-to-end variant немного лучше head-blind baseline, но всё равно разрушен: math KLD 0.240 вместо 0.360, Russian 0.828 вместо 1.237, English 0.353 вместо 0.559; для сравнения scalar4 даёт 0.018/0.038/0.034. Он выглядит приемлемым только на structured JSON (head-aware KLD 0.009), где baseline sensitivity к PLE низкая. Дополнительное structural ограничение: 1997 из 43739 runtime-probe rows адресуются более чем одним distinct head/context, а row-patch может хранить только одно context-dependent prediction на row; следовательно, end-to-end compositional measurement является approximation даже до вопроса о hash-collision semantics. Поэтому compositional replacement в проверенном виде — NO-GO.

Прямые ответы на deletion fractions:

| удалено PLE | retained exact storage | math KLD | Russian KLD | English KLD | verdict |
|---:|---:|---:|---:|---:|---|
| 50% | 19.09 GiB | 0.135 | 0.190 | 0.103 | NO-GO для strict quality; хуже и дороже scalar4 |
| 75% | 9.56 GiB | 0.223 | 0.950 | 0.236 | NO-GO |
| 90% | 3.83 GiB | 0.580 | 1.777 | 0.995 | NO-GO |
| 99% | 0.39 GiB | 1.322 | 3.439 | 2.141 | NO-GO, почти zero ablation |

Эти значения относятся к combined importance-aware retention (projection sensitivity + calibration frequency + domain breadth). Random uniform retention хуже или сопоставим; sparse frequency/domain-only retention не спасает редкие языковые/математические паттерны.

## Лучший measured random-access кандидат

`scalar_affine_row4`: row-wise affine zero/scale, uniform 4 bits/component, contiguous 68-byte record на строку. Hash semantics и addressing не меняются.

| metric | value |
|---|---:|
| bytes/row | 68.00 |
| compression vs BF16 | 3.76x |
| PLE-only logical size | 10.133 GiB |
| relative L2 | 0.0993 |
| frequency-weighted projection error | 0.0903 |
| math mean KLD | 0.017917 |
| Python mean KLD | 0.01082 |
| JavaScript mean KLD | 0.022256 |
| Polish mean KLD | 0.049613 |
| Russian mean KLD | 0.03832 |
| structured JSON mean KLD | 0.001683 |
| math median / p90 / max KLD | 0.001859 / 0.025788 / 0.657144 |
| math RMS token-probability change | 5.63% |
| Russian same-top-p | 92.52% |

PPL почти не меняется и иногда улучшается: math BF16 2.1604 -> scalar4 2.1802, Python 2.8250 -> 2.8142, Russian 11.1209 -> 11.2503. Это **не доказательство улучшения модели**: KL и RMS delta p показывают, что next-token distribution изменилась. Поэтому PPL здесь использован только как NLL measurement, а не как самостоятельный quality proof.

## Самый компактный quality-equivalent вариант

`zstd64_scalar_affine_row4` — lossless bounded-block entropy coding тех же scalar4 indices:

1. rows хранятся независимыми zstd blocks по 64 rows;
2. uint64 block offset table учтён в byte accounting;
3. lookup decompresses только один bounded block, а не всю таблицу;
4. decoded output bit-exactly совпадает с `scalar_affine_row4`, поэтому NLL/KL идентичны.

Projected size: 63.85 bytes/row, 4.01x, 9.514 GiB PLE-only. Это measured zstd ratio на heldout sample, не готовая llama.cpp implementation.

Adaptive exact-hot hybrid `zstd64_adaptive_scalar4_recurrent_exact` занимает почти столько же — 63.86 bytes/row. Его end-to-end эффект маленький и mixed: math mean KLD 0.019 против 0.018 у uniform scalar4, English 0.041 против 0.034, но Russian 0.036 против 0.038. Поэтому uniform scalar4 остаётся более простым recommended baseline, а adaptive hybrid — только Pareto-adjacent alternative с более сложным two-part decoder. Frequency-weighted projection error падает с 0.0903 до 0.0452, но recurrent exact rows составляют в среднем только 0.0501 из 16 rows/token на math и 0.0125 на Russian; большинство parallel head rows остаются quantized cold rows.

Более агрессивный `scalar_affine_row3` занимает 52 bytes/row fixed-layout или measured zstd64 projection около 51.24 bytes/row (7.63–7.75 GiB). На English/Russian/Polish/JSON его mean KLD остаётся заметно ниже math degradation, но math mean KLD вырастает до 0.068 против 0.018 у scalar4. Поэтому минимальный measured размер зависит от quality gate: около **9.51 GiB** для строгого engineering gate 0.03–0.05 nats/token и около **7.63 GiB** только если math degradation около 0.1 nats/token признаётся приемлемой. Ниже этого measured general-purpose candidates либо удаляют слишком много rows, либо разрушают rare/domain tails.

## Почему более сильное сжатие разрушает качество

### 1. Exact/entropy coding BF16 не даёт several-fold

Measured zstd BF16 block compression: 200.60 bytes/row вместо 256, то есть только 1.28x. Order-0 entropy estimate — 169.60 bytes/row. Нижний мантиссный байт BF16 почти случаен: 7.9707 bits/component из 8. Lossless compression не является путём к 3–4x.

### 2. Duplicate/similar-row redundancy отсутствует

В 21,783 реальных traced rows exact duplicates: 0. PCA energy: top-32 только 0.3092, top-64 только 0.5575. Mean nearest-neighbor relative distance 1.0480. Поэтому full-row sharing и row-level VQ дают relative error около 0.96.

### 3. PQ/RVQ/multi-stage/rotation уступают scalar quantization

`scaled_pq4_k4096` при 50 bytes/row имеет relative error 0.1770; `scaled_pq4_k1024` при 42 bytes/row — 0.2333. Это лучше старых small-codebook methods, но хуже scalar affine row3/4. Sparse correction улучшает row error, но при одинаковых ~66–68 bytes/row `scaled_pq4_k1024_sparse8` имеет math mean KLD 0.040369, а uniform scalar4 — 0.017917. RVQ остаётся catastrophic в компактном диапазоне: `scaled_rvq4_k1024` при 7 bytes/row имеет relative error 0.8821. Rotation и PCA-balanced permutation не помогают: `scaled_rotpq4_k1024` — 0.2331, `scaled_pcabalpq4_k1024` — 0.2333.

### 4. Non-uniform scalar codebooks улучшают L2, но не end-to-end KL

`scalar_cb_affine_row4` снижает relative L2 с 0.0993 до 0.0888, но math mean KLD ухудшается до 0.023118 против 0.017917 у uniform scalar4. Это прямое подтверждение, что row reconstruction error или cosine-like proxy нельзя использовать как единственный критерий качества.

### 5. RAM <= 2 GiB находится в catastrophic rate region

Для RAM <= 2 GiB только на PLE нужно максимум `2 GiB / 160,003,584 rows = 13.4 bytes/row`. Все measured methods в этом диапазоне имеют catastrophic reconstruction/projection errors: например `sensitivity_pq8_k256` при 16 bytes/row уже имеет relative error 0.6300, а adaptive low-bit variants около 11.25 bytes/row — около 0.88. Quality-preserving scalar4 область — 64–68 bytes/row, то есть 9.5–10.1 GiB только для PLE, до core/runtime/KV.

## Математическое ограничение

Gaussian reverse-waterfilling surrogate по measured covariance требует примерно 52.99 bytes/row уже для relative L2 = 0.1. Это не universal proof для не-Gaussian rows, но measured scalar4 находится рядом с этой областью: 68 bytes/row fixed, relative L2 = 0.0993; zstd64 снижает storage до 63.85 bytes/row без изменения output. Следовательно, practical codec уже близок к информационному rate-distortion massif: дальнейшее several-fold уменьшение ниже ~50 bytes/row должно увеличивать distortion выше уровня, который уже даёт measurable KL tails. Measured scalar3 подтверждает это: 52 bytes/row, relative error 0.2129, math mean KLD 0.067669 вместо 0.017917.

Отдельное exact-coding ограничение жёстче: почти случайный low mantissa byte требует порядка 128 bytes/row даже при идеально предсказуемом high byte. Универсальной математической теоремы невозможности approximate compression нет, но measured covariance + entropy + отсутствие duplicates объясняют, почему post-hoc codecs упираются в 60–70 bytes/row.

## Random access и latency

Direct fixed-layout scalar4 decode — 749117.3 tokens/s на AVX2 VM microbenchmark; scalar codebook variant — 512787.9 tokens/s. Это намного выше 100 tokens/s, поэтому decode compute не bottleneck. Для zstd64 measured Python-wrapper decode bounded 64-row block занял около 8.66 us; даже pessimistic 16 independent blocks/token остаются выше 100 tokens/s, хотя production C implementation не писалась.

Storage latency отдельно: случайные reads на VM около 85–91 us почти не зависят от 32/256/4096 bytes из-за page/IO granularity. Compressed bytes помогают RAM residency и bandwidth, но не устраняют random-page access pattern.

## Что остаётся непроверенным

1. Training-aware или fine-tuned PLE compression, где downstream weights адаптируются к quantization noise.
2. Намного большие offline codebooks, обученные на миллионах строк, включая non-greedy residual optimization.
3. Structured sparsity или learned transform coding с downstream Jacobian, а не projection surrogate.
4. Полная compressed-storage implementation в llama.cpp не писалась: random access проверен fixed-layout accounting и AVX2 decode microbenchmark, а end-to-end patch использовал BF16 GGUF как controlled substrate.
5. End-to-end probes ограничены exact 512 heldout tokens на домен и двумя 256-token chunks; llama.cpp оценивает вторую половину каждого chunk, то есть 256 scored positions per probe. Этого достаточно для controlled comparison и обнаружения KL/RMS changes, но это не long-context benchmark и не full-probe scoring of every position.
6. Zstd+adaptive hybrid — byte-accounted composition measured components, не отдельно реализованный storage engine.

## Итоговый ответ

**PLE можно сократить примерно в 3.76x fixed-layout или около 4.01x bounded-block entropy hybrid с быстрым random access и умеренным, но clearly measurable distribution change.** Это не является строгим сохранением качества: mean KLD для scalar4 доходит до 0.034 nats/token на English и 0.050 на Polish, RMS probability change — несколько процентов, а rare-token tails остаются. В serialized checkpoint это экономит примерно 28.01 GiB для fixed scalar4 или 28.63 GiB для measured zstd64 scalar4 projection — около 27.05% полного checkpoint payload. Relaxed scalar3 frontier экономит около 30.51 GiB, но с math KLD 0.068. Для исходного RAM <= 2 GiB target такой путь недостаточен; поэтому практический verdict для исходных constraints — **NO-GO**, несмотря на то что codec-only результат существенно лучше прежних 1/2-bit выводов.
