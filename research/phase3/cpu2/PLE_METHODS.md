# Phase 3 CPU2: методы сжатия PLE и random-access layout

## Проверенная структура PLE

Проверен оригинальный checkpoint `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, через HTTP range reads и safetensors headers. Полный BF16 checkpoint не скачивался.

| Свойство | Измеренное значение |
|---|---:|
| shard count (`split_ngram_parts`) | 128 |
| shape каждого shard | 1,250,028 x 128 |
| dtype | BF16 |
| физические rows | 160,003,584 |
| bytes/row | 256 |
| logical payload | 40,960,917,504 bytes |
| head count | 16 = 2 n-gram sizes x 8 heads |
| сумма logical head vocab sizes | 160,003,086 |
| padding tail | 498 rows |

Глобальный row id отображается как `shard = row // 1_250_028`, `local = row % 1_250_028`. Hash semantics и addressing не изменялись. auxiliary tensors `key_proj` (8192x2048), `value_proj` (2048x2048), `conv1d`, offsets и vocab sizes прочитаны из checkpoint и использованы для sensitivity metrics.

## Lookup traces и split

Использованы реальные tokenizer lookup traces для шести доменов: math, Python, JavaScript, Polish, Russian и structured JSON. Каждый файл разделён пополам: первая половина calibration, вторая heldout. Fitting sample: 12,288 уникальных calibration rows. Evaluation sample: 9,177 heldout rows, стратифицированных по доменам. Всего через HTTP range reads получено 21,783 реальные BF16 rows.

Важное свойство lookup distribution: только 0.1345 heldout rows уже встречались в calibration; по accesses покрытие 0.2975. Доля singleton rows: calibration 0.8611, heldout 0.8417. Поэтому frequency-only adaptive precision заранее не знает большинство будущих rows.

## Исследованные методы

1. **Product Quantization (`pq8`, `pq4`, high-cardinality variants)**: фиксированный bit-aligned индекс для каждого субвектора; random access по fixed offset.
2. **Scaled PQ**: тот же PQ плюс BF16 RMS scale на строку.
3. **Residual Vector Quantization (`rvq2/4/8`, high-cardinality variants)**: аддитивные full-width stages; fixed bit offset.
4. **Scaled RVQ / multi-stage codebooks**: RMS scale плюс несколько residual stages.
5. **Sparse residual correction**: base PQ/RVQ плюс fixed top-k residual entries `(u8 coordinate, BF16 value)`, без variable-length decoding.
6. **Adaptive precision**: low-bit hot/cold screen с row directory плюс frequency-adaptive scalar4: recurrent calibration rows (`count > 1`) exact BF16 или scalar6, остальные scalar4; sorted hot-row index учтён в bytes.
7. **Entropy coding**: zstd level 19 для BF16 rows, PQ index streams и high-bit scalar index streams в bounded blocks (16/64/256 rows) с block offset table; не требуется декомпрессия всей таблицы.
8. **Joint encoding repeated/similar rows**: exact duplicate scan и full-row VQ (`rowvq_k256/k1024`).
9. **Sensitivity-whitened PQ**: quantization в координатах whitening по key/value projection Gram matrix.
10. **Orthogonal rotation PQ**: random rotation и PCA-balanced permutation перед high-cardinality PQ; inverse dense transform при decode (4 records).
11. **Hybrid methods**: scaled PQ base + sparse correction, PQ+RVQ residual hybrids, high-cardinality codebooks и high-cardinality PQ+sparse residuals (16 дополнительных records).
12. **High-bit scalar quantization**: symmetric/asymmetric uniform scalar quantization 3–6 bits/component, row-wise affine zero/scale и group-wise affine variants. Это принципиально отличается от старых 1/2-bit PLE screens.
13. **Non-uniform scalar codebooks**: глобальные BF16 1-D KMeans codebooks в row-affine или mean/RMS normalized units; fixed bit width сохраняет random access.
14. **Clipping + sparse scalar correction**: quantile clipping для row range плюс fixed sparse correction; fixed physical size сохраняет addressing.

## Метрики качества

Cosine similarity не использовалась как критерий. Для всех методов на одних и тех же rows измерены:

- relative L2 row reconstruction error;
- projection-energy weighted error через Gram matrix реальных `key_proj`/`value_proj`;
- frequency-weighted projection error по реальному heldout lookup trace;
- отдельная ошибка для rows, не виденных в calibration;
- domain-specific projection error для math/code/multilingual/JSON;
- для gated candidates — end-to-end NLL/PPL и KL divergence через CPU llama.cpp после patching только используемых rows.

## Random-access свойства

Fixed-length PQ/RVQ/sparse/scalar formats сохраняют direct row addressing. Для high-cardinality PQ+sparse hybrid физический layout должен быть row-interleaved: 40 bytes packed 10-bit PQ indices + 2 bytes BF16 scale + 8 bytes sparse coordinates + 16 bytes BF16 sparse values = 66 bytes contiguous на row; split arrays означали бы несколько независимых random reads и не используются как целевой storage layout. High-bit scalar row4/row5 formats — contiguous bit-packed indices плюс BF16 zero/scale, без directories. Entropy variants допускают только bounded block decode, не full-table decompress. Frequency-adaptive scalar format использует две fixed-width partitions и sorted uint32 hot-row index; стоимость index включена в bytes. Decode microbenchmark компилирован с AVX2/FMA и без AVX512. Storage latency измерена отдельно: compressed row size не убирает страничную granularity случайного чтения.

## Воспроизведение

- `experiments/phase3_ple_compression.py` — основной screen;
- `experiments/phase3_extended_rvq.py` — high-cardinality/multi-stage extension;
- `experiments/phase3_highcard_sparse.py` — high-cardinality PQ + sparse residual hybrids;
- `experiments/phase3_rotation_pq.py` — random/PCA-balanced orthogonal rotation PQ;
- `experiments/phase3_scalar_highbit.py`, `experiments/phase3_scalar_codebook.py`, `experiments/phase3_scalar_clipped.py`, `experiments/phase3_scalar_entropy.py`, `experiments/phase3_adaptive_scalar.py` — high-bit/non-uniform/adaptive scalar codecs и entropy measurements;
- `experiments/phase3_prepare_endtoend_probes.py` — exact 512-token heldout probe generation;
- `experiments/phase3_endtoend_eval.py` — CPU llama.cpp patching/NLL/KL;
- `benchmarks/phase3_ple_random_access.c` — decode microbenchmark;
- raw artifacts: `results/phase3/cpu2/`.

End-to-end runtime — CPU-only llama.cpp commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`, ISTA IQ3_XXS core + BF16 PLE GGUF. Это controlled surrogate: core quantization одинакова во всех сравнениях, меняются только PLE rows. Абсолютный PPL не является BF16 reference полного checkpoint. Сами compressed formats не интегрированы в llama.cpp; их latency проверена отдельным fixed-layout AVX2 decode microbenchmark, а RAM residency в CSV является logical projection.

## Zero/deletion/compositional continuation

Добавлены controlled experiments без изменения hash semantics и без decompressing full table:

1. **Zero-PLE ablation**: все rows заменены нулями только внутри rows, реально используемых exact 512-token probe; original bytes restored byte-exactly. Это измеряет sensitivity logits/NLL к PLE, а не является compressed candidate.
2. **Uniform random retention**: deterministic mixed-row-id retention для 50/25/10/1% таблицы; storage считает exact BF16 payload плюс sparse sorted row ids или bitmap+blocked-rank metadata, выбирая более дешёвый random-access representation.
3. **Importance-aware retention**: score = projection-energy percentile + calibration frequency + domain breadth, где breadth — число calibration domains, содержащих row хотя бы раз; English включён в scoring calibration. Frequency не используется как единственная метрика. Thresholds калибруются на 4,096 uniform random table rows, прочитанных из локального BF16 PLE GGUF; heldout quality не участвует в выборе threshold.
4. **Frequency-tiered retention**: recurrent calibration rows exact, singleton calibration rows scalar4, unseen rows zero; sparse partition ids учтены.
5. **Domain-aware retention**: calibration rows каждого домена сохраняются exact, остальные rows zero. Помимо шести исходных доменов добавлен маленький WikiText-2 English probe (`english_2048.txt`, exact 512 heldout tokens), потому что в исходных artifacts не было generic English text.
6. **Compositional replacement**: редкие n-gram rows предсказываются из existing token embeddings. Token embedding сжимается seeded random projection до 32 dims; bigram feature `[z0,z1,z0*z1]`, trigram feature `[z0,z1,z2,z0*z1,z0*z2,z1*z2]`; ridge linear и 512-hidden ELM обучаются только на calibration contexts. Дополнительно проверены head-aware variants: one-hot head input для ELM и one-hot×context interactions для linear ridge, потому что один n-gram context адресует 8 разных heads. Serialized BF16 decoder weights учтены; random projection regenerates from seed и не хранится как table payload.
7. **End-to-end teacher comparison**: BF16 baseline logits/NLL собраны на тех же exact probes; compressed/retention/compositional variants сравниваются через mean/median/p90/max KL, delta NLL/PPL, RMS token-probability change и same-top-p percentage. Каждый probe исполняется как two 256-token chunks; llama.cpp оценивает каждый chunk как independent sequence с нулевой начальной position, поэтому row selection для patching независимо сбрасывает n-gram history на каждом chunk boundary. Scored positions — вторая половина каждого chunk.

Новые reproducible scripts: `phase3_prepare_english_probe.py`, `phase3_retention.py`, `phase3_importance_retention.py`, `phase3_random_retention.py`, `phase3_compositional.py`; patch runner остаётся `phase3_endtoend_eval.py`.
