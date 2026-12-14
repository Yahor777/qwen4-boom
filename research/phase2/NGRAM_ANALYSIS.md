# Phase 2: углубленный анализ PLE/N-gram embeddings

## Точная структура lookup

Из llama.cpp `qwen4exp` и GGUF metadata извлечён exact static hash:

- 2 ngram orders: bigram/trigram;
- 8 heads per order, всего 16 rows/token;
- row width 128 components;
- BF16 row = 256 bytes;
- всего 160,003,584 rows, tensor payload 40,960,917,696 bytes = 38.145 GiB.

`experiments/ngram_trace_analysis.py` строит exact row traces без model inference. Это не functional importance, только access statistics.

## Access pattern на WikiText bounded splits

| split | tokens | unique touched rows | repeat fraction | LRU hit 4096 rows |
|---|---:|---:|---:|---:|
| calibration | 86,243 | 896,301 | 0.3505 | 0.1404 |
| validation | 45,471 | 459,356 | 0.3686 | 0.1698 |
| heldout | 45,911 | 442,830 | 0.3972 | 0.1838 |

Распределение очень flat:

- top 0.1% unique rows calibration покрывает только 9.7% accesses;
- top 1% покрывает 19.3%;
- top 10% покрывает 38.3%;
- overlap unique rows calibration/heldout мал: 63,400 rows, 7.07% calibration unique или 14.32% heldout unique.

Простое удаление редких rows по calibration frequency не является безопасным quality-preserving методом: frequency skew существует, но хвост огромен и cross-split overlap ограничен.

## Cache/storage simulation

`results/phase2/ngram_cache_simulation.json` моделирует compressed row object cache. Для scalar 2-bit rows с padding до 36 bytes:

| cache | validation LRU hit | static frequency preload hit | oracle/Belady |
|---|---:|---:|---:|
| 16 MiB | 0.3686 | 0.3176 | 0.3686 |
| 64 MiB | 0.3686 | 0.3496 | 0.3686 |
| 256 MiB | 0.3686 | 0.3496 | 0.3686 |

При compressed size даже 16 MiB вмещает примерно 466k rows, почти все unique rows bounded validation trace, поэтому LRU и oracle совпадают с repeat fraction. Static preload почти не уступает, что показывает стабильность frequency distribution, но не решает проблему хвоста.

Физический storage effect важнее logical bytes:

- logical compressed bytes/token при 36B rows: 576 bytes;
- 16 row lookups почти всегда попадают в 16 разных 4KiB pages;
- filesystem 4KiB read amplification: 65,536 bytes/token;
- при ideal 512B sector-aligned direct I/O: 8,192 bytes/token.

Для BF16 rows logical bytes/token 4096, но physical read amplification остаётся той же, потому что row меньше сектора/page. Следовательно, compression PLE в первую очередь уменьшает total disk size и cache footprint, а не пропорционально уменьшает random-read traffic. При 100 tokens/s даже 1600 random row reads/s — небольшая IOPS нагрузка для NVMe; PLE streaming не является главным bottleneck.

## Weight-level quantization screen

Codebooks fitting использовали только calibration/uniform rows. Error metrics — распределения, не только mean; здесь приведены mean relative Frobenius errors.

| method | approx bytes/row | size ratio | random-row rel. error | validation embedding rel. error | key projection rel. error |
|---|---:|---:|---:|---:|---:|
| scalar Lloyd 1-bit RMS | 18 | 0.0703 | 0.6006 | 0.6008 | 0.4172 |
| scalar Lloyd 2-bit RMS | 34 | 0.1328 | 0.3396 | 0.3405 | 0.1842 |
| scalar Lloyd 3-bit RMS | 50 | 0.1953 | 0.1833 | 0.1841 | 0.0890 |
| scalar Lloyd 4-bit maxabs | 66 | 0.2578 | 0.0913 | 0.0915 | 0.0427 |
| PQ subdim4 k256 | 32 | 0.1250 | 0.3249 | не оценено | не оценено |
| GGUF IQ4_NL measured | 72 | 0.28125 | 0.0759 | не оценено | не оценено |
| GGUF Q2_0 measured | 36 | 0.1406 | 0.7152 | не оценено | не оценено |
| GGUF Q1_0 measured | 18 | 0.0703 | 0.5997 | не оценено | не оценено |

Scalar Lloyd 2-bit даёт заметно меньшую weight error, чем generic GGUF Q2_0 при сопоставимом byte budget. Но это всё ещё approximate compression; weight error сам по себе не является качеством модели.

## End-to-end surrogate PPL

Surrogate method временно заменяет только rows, нужные evaluation text, их compressed-then-reconstructed BF16 values, запускает настоящий llama.cpp inference и восстанавливает exact original bytes. Это измеряет численное качество compression, но не compressed speed/storage.

Validation first 2048 tokens:

| method | bytes/row | validation PPL |
|---|---:|---:|
| BF16 baseline | 256 | 4.4655 ± 0.3203 |
| scalar Lloyd 2-bit RMS | 34 | 4.5161 ± 0.3220 |
| scalar Lloyd 1-bit RMS | 18 | 4.5926 ± 0.3315 |
| GGUF Q2_0 | 36 | 4.6166 ± 0.3327 |
| GGUF Q1_0 | 18 | 4.6040 ± 0.3345 |
| existing IQ4_NL shard | 72 | 4.4142 ± 0.3154 |

Full heldout, 89 chunks по 512 tokens:

| method | heldout PPL |
|---|---:|
| BF16 baseline | 7.4901 ± 0.1332 |
| scalar Lloyd 2-bit RMS | 7.5805 ± 0.1351 |
| scalar Lloyd 1-bit RMS | 7.7626 ± 0.1399 |

Относительное увеличение PPL для 2-bit scalar Lloyd: `(7.5805/7.4901-1)=1.21%`; для 1-bit scalar Lloyd: `(7.7626/7.4901-1)=3.64%`. Это согласуется по порядку величины с external low-bit ngram literature, но является нашим независимым bounded measurement на Qwen4-35B-A3B.

## Decode/index microbenchmark

C/AVX2 benchmark `benchmarks/ngram_decode_bench.c`, synthetic packed tables, isolates decode/index arithmetic:

| method | ns/component | equivalent decode tokens/s | compressed bytes/token |
|---|---:|---:|---:|
| BF16 copy+convert | 0.391 | 1,249,005 | 4096 |
| scalar 2-bit Lloyd decode | 0.572 | 853,209 | 544 |
| PQ subdim4 copy | 0.256 | 1,906,082 | 512 |

Это не production kernel и не полная модель памяти/диска, но опровергает вывод, что LUT/index decoding сам по себе обязан быть bottleneck. Даже scalar implementation имеет запас несколько порядков над целью 100 tokens/s.

## Вывод по PLE

PLE является наиболее подтверждённым compression target:

- 2-bit Lloyd-like representation уменьшает table с 38.145 GiB до примерно 5.07 GiB перед контейнерной metadata;
- bounded heldout PPL degradation составил около 1.2%;
- random access сохраняется;
- decode arithmetic дёшев;
- caching умеренно помогает, но streaming PLE не главный bottleneck.

Нельзя утверждать сохранение всех способностей модели: нужны более широкие benchmarks, long context, multilingual и code/math. Но hypothesis “PLE можно сжать примерно в 7.5× с малой качественной потерей” теперь имеет end-to-end evidence.
