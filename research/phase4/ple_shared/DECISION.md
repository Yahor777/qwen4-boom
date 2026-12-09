# Phase 4 Agent 4 — Shared Compositional PLE Representations: DECISION

## Вердикт

**NO-GO для проверенных post-hoc shared compositional PLE representations.**

Ответ на главный вопрос: **в рамках проверенных bounded методов мы не можем отказаться от независимого хранения каждой PLE row и перейти к compact shared representation без разрушения качества.** Это не универсальная математическая теорема невозможности: не выполнялись full fine-tuning, exact DCCL-CARVQ и обучение на миллионах/всех rows. Но оба исследованных post-hoc направления провалили заранее зафиксированные gates.

Количественное основание:

- лучший size-compliant additive candidate `M16/K512` занимает **2.882 GB**, но validation frequency-weighted relative L2 **0.606** вместо gate `<=0.33`;
- лучший reconstruction-only additive grid point `M16/K1024` улучшается только до **0.524** при уже превышающем gate размере **3.204 GB**;
- reduced-width corrective decoder `m=1/2/4` почти не исправляет базовый `M8/K256`: weighted error остаётся **0.820–0.823**;
- strict multi-hash почти идеально запоминает calibration rows (`train weighted error 0.0017` для 1GB/H8), но unseen validation rows имеют mean relative error **1.010**;
- collision-pressure diagnostic для реального full-table масштаба даёт validation weighted error **0.979** при 1GB/H8 и **0.964** даже при 2.5GB/H4;
- controlled end-to-end additive `M16/K512` имеет max domain mean KLD **0.221** и mean domain KLD **0.104**, то есть не проходит strong gate `max<=0.05, mean<=0.03`;
- multi-hash end-to-end катастрофичен на general domains: max domain mean KLD **1.395**.

## Evidence labels и teacher limitation

- **MEASURED:** reconstruction на реальных BF16 PLE rows, serialization roundtrips, CPU decode microbenchmarks, controlled llama.cpp PPL/KL patch evaluation, serialized 1GB multi-hash artifact random-access probe.
- **PROJECTED:** полные additive/multi-hash artifact sizes для всех 160,003,584 rows, если полный artifact не был сериализован.
- **ANALYTICAL:** slot/count/byte accounting formulas.
- **SURROGATE:** end-to-end substrate `IQ3_XXS core + exact/patched BF16 PLE`; это controlled comparison, но не полная BF16 модель.

Полный BF16 inference недоступен без скачивания 105.842 GiB checkpoint. Локальный BF16 PLE artifact проверен byte-exact против pinned HF revision на случайных 64 rows, но core остаётся quantized surrogate. Поэтому никакой результат здесь нельзя называть доказательством сохранения качества полной BF16 Qwen4.
Локальный Phase 4 cache/artifacts/logits на момент consolidation: **1,079,686,187 bytes** из бюджета 2,147,483,648 bytes; веса и cache не коммитятся.

## Данные и leakage audit

Calibration — первая половина каждого domain probe; validation — вторая половина. Exact validation text needles в calibration не найдены ни для одного домена. Естественное повторение n-gram rows измерено отдельно:

| domain | validation unique rows | fraction seen in calibration |
|---|---:|---:|
| english | 13880 | 12.41% |
| javascript | 10912 | 25.81% |
| json_tool | 2880 | 77.50% |
| math | 14014 | 4.64% |
| polish | 14040 | 7.64% |
| python | 11656 | 13.73% |
| russian | 15856 | 5.77% |
| **union** | **82257** | **13.34%** |

Structured JSON повторяем и поэтому не является general-domain evidence: 77.5% его validation rows уже встречались в calibration. Результаты unseen rows анализировались отдельно.

## Track A — additive dictionary / residual additive quantization

Implementation: usage-weighted kmeans initialization, greedy residual assignment, optional weighted backfitting, bitpacked per-row codes, exact byte accounting. Validation rows encode greedy against frozen original BF16 row vectors; validation text/frequencies не использовались для обучения codebooks.

| config | physical PLE GB | validation weighted rel-L2 | p90 | unseen mean | decode rows/s | Gate S1 |
|---|---:|---:|---:|---:|---:|---|
| additive_m16_k512 | 2.882 | 0.606 | 0.721 | 0.688 | 471,941 | FAIL |
| additive_m16_k1024 | 3.204 | 0.524 | 0.651 | 0.621 | 416,668 | FAIL |
| additive_m8_k1024 | 1.602 | 0.701 | 0.831 | 0.800 | 741,865 | FAIL |
| additive_m8_k256 | 1.281 | 0.823 | 0.904 | 0.874 | 766,607 | FAIL |

Все конфигурации проходят roundtrip и decode-throughput часть gate, но проваливают reconstruction quality. Компактные конфигурации хуже: `M8/K256` имеет weighted error 0.823. Structured JSON выглядит лучше других доменов только из-за повторяемости, но не спасает general rows.

### Reduced-width corrective decoder

| config | physical GB | effective bytes/row excluding shared | validation weighted rel-L2 | correction rows/s |
|---|---:|---:|---:|---:|
| corrective_additive_m8_k256_z1 | 1.601 | 10.0 | 0.823 | 1,938,529 |
| corrective_additive_m8_k256_z2 | 1.921 | 12.0 | 0.823 | 70,153 |
| corrective_additive_m8_k256_z4 | 2.561 | 16.0 | 0.820 | 1,702,016 |

Corrective decoder не даёт практически значимого исправления: даже z4 снижает weighted error лишь с 0.82305 до 0.81965, одновременно увеличивая physical size до 2.561 GB. Per-row FP16 latents полностью включены в byte accounting. Это не exact DCCL-CARVQ, а bounded reduced-width CARVQ-style diagnostic; тем не менее локальный neural decoder в таком бюджете не показал спасительного эффекта.

## Track B — deterministic multi-hash shared tables

Implementation: deterministic splitmix64 hash assignment, `H` BF16 shared tables, reconstruction как сумма `H` slot vectors без per-row indices/metadata. Обучение — weighted least squares только по calibration rows. Исходная PLE row-addressing semantics не менялась: splitmix64 используется только внутри compression representation. Strict full-budget layout является collision-optimistic, потому что calibration union содержит только 78,783 unique rows из 160,003,584 возможных. Поэтому дополнительно сделан scaled-collision diagnostic, где slots масштабируются пропорционально `calibration_rows/TOTAL_ROWS`; он не является artifact candidate, а показывает interference при полном row inventory.

| diagnostic | budget/config | physical bytes used in diagnostic | train weighted err | validation weighted err | unseen mean |
|---|---|---:|---:|---:|---:|
| collision-optimistic strict | 1.0GB/H4 | 1,000,000,000 | 0.003 | 0.723 | 1.010 |
| collision-optimistic strict | 1.0GB/H8 | 1,000,000,000 | 0.002 | 0.723 | 1.010 |
| collision-optimistic strict | 1.0GB/H10 | 1,000,000,512 | 0.002 | 0.723 | 1.010 |
| collision-optimistic strict | 1.5GB/H4 | 1,499,999,744 | 0.003 | 0.720 | 1.007 |
| collision-optimistic strict | 1.5GB/H8 | 1,499,998,720 | 0.001 | 0.720 | 1.007 |
| collision-optimistic strict | 1.5GB/H10 | 1,499,999,232 | 0.002 | 0.720 | 1.007 |
| collision-optimistic strict | 2.5GB/H4 | 2,500,000,256 | 0.003 | 0.718 | 1.004 |
| collision-optimistic strict | 2.5GB/H8 | 2,500,000,256 | 0.001 | 0.718 | 1.004 |
| collision-optimistic strict | 2.5GB/H10 | 2,499,999,232 | 0.002 | 0.718 | 1.004 |
| collision-scaled diagnostic | 1.0GB/H4 | 1,117,696 | 0.936 | 0.979 | 1.036 |
| collision-scaled diagnostic | 1.0GB/H8 | 1,118,720 | 0.936 | 0.979 | 1.036 |
| collision-scaled diagnostic | 1.0GB/H10 | 1,116,672 | 0.936 | 0.979 | 1.036 |
| collision-scaled diagnostic | 1.5GB/H4 | 1,676,800 | 0.910 | 0.972 | 1.048 |
| collision-scaled diagnostic | 1.5GB/H8 | 1,675,776 | 0.910 | 0.972 | 1.048 |
| collision-scaled diagnostic | 1.5GB/H10 | 1,677,312 | 0.910 | 0.972 | 1.048 |
| collision-scaled diagnostic | 2.5GB/H4 | 2,793,984 | 0.865 | 0.964 | 1.069 |
| collision-scaled diagnostic | 2.5GB/H8 | 2,793,984 | 0.865 | 0.964 | 1.069 |
| collision-scaled diagnostic | 2.5GB/H10 | 2,793,472 | 0.865 | 0.964 | 1.069 |

Strict training error обманчиво мал, потому что большие таблицы почти не имеют collisions на маленьком calibration subset. Даже в этом благоприятном режиме unseen rows восстанавливаются примерно как ноль (`mean relative error ~=1`). При масштабированном collision pressure обучение разрушает и calibration rows. Это прямое опровержение гипотезы, что deterministic multi-hash может быть compact general replacement без per-row metadata.

### Serialized random-access artifact

Для strict 1GB/H8 был физически сериализован dense artifact ровно **1,000,000,000 bytes** (1.000 GB): 512-byte header + BF16 table. Random-access probe читал только `H x 256 bytes` на logical row без full-table decompression. Roundtrip exact: `True`; mean latency **47.91 us/row**, **20872 rows/s**. Artifact удалён после verification для соблюдения cache budget; SHA256 сохранён в `multihash_physical_artifact.json`.

Vectorized in-RAM decode benchmark той же таблицы: **178604 random rows/s**, effective bandwidth около **366 MB/s**; hot rows **773727 rows/s**. Cache hit rate напрямую не измерен: hardware perf counters недоступны на VM. Это microbenchmark decode path, не integrated production runtime.

## Physical storage formats и random-access decoder

### Additive layout (PROJECTED full-table artifact)

1. 64-byte alignment/header;
2. `M` shared BF16 codebooks, каждая `K x 128`, contiguous;
3. fixed-offset per-row codes: row `r` начинается на `header + codebook_bytes + r * ceil(M*log2(K)/8)`;
4. codes packed row-major little-endian bitstream без дополнительного per-row metadata; row ID является implicit address;
5. decode: bounded read индексов одной row, затем сумма `M` codebook vectors.

Полный artifact не строился из-за negative screen; packed/unpacked roundtrip и vectorized decode проверены на validation rows. Поэтому полный размер — точный PROJECTED accounting, а не MEASURED serialized full artifact.

### Multi-hash layout (MEASURED для 1GB/H8)

1. 512-byte header `Q4PLEMH1` с width/hash-count/slot-count;
2. dense BF16 shared tables contiguous; slot `s` читается по fixed offset `header + s*256` без per-row indices;
3. row reconstruction: `H` deterministic splitmix64 lookups и сумма `H` vectors;
4. полная таблица никогда не decompress'ится при startup.

## Controlled end-to-end PPL/KL evaluation

Методика: rows для ровно двух 256-token chunks каждого validation probe временно patch'ились в local BF16 PLE GGUF, после чего `llama-perplexity --kl-divergence` сравнивал patched logits с exact BF16-PLE baseline на том же IQ3_XXS core. После каждого run original bytes восстанавливались; все candidate runs имеют `restored_exact_original_rows=true`. Это **MEASURED controlled surrogate**, не end-to-end validation полной BF16 модели и не compressed-runtime implementation.

### Aggregate

| method | physical PLE GB | mean domain KLD | max domain KLD | min top-1 agreement |
|---|---:|---:|---:|---:|
| scalar1_rms | 2.880 | 0.095 | 0.186 | 85.04% |
| scalar2_rms | 5.440 | 0.042 | 0.078 | 89.76% |
| scalar_affine_row4 | 10.880 | 0.020 | 0.033 | 92.52% |
| additive_m16_k512 | 2.882 | 0.104 | 0.221 | 83.07% |
| multihash_strict_calibration_b1000m_h8 | 1.000 | 0.528 | 1.395 | 53.94% |

Примечание: llama.cpp называет метрику `Same top p`, но в коде это exact top-1 agreement (`imax == imax_base`). Отдельный nucleus top-p overlap этим binary не вычисляется; вероятностные изменения дополнительно видны через KL, ΔNLL и RMS Δp в raw CSV/JSON.

Controlled patch evaluation RSS upper-level monitor достигал примерно **17.8 GiB** из-за mmap/core+BF16 PLE surrogate substrate; peak VRAM **0 MiB**, потому что все runs CPU-only. Mean wall time на probe обычно около 30–45 секунд и включает model load/inference; это не compressed-format loading time.

### Per-domain results

| domain | baseline PPL | method | PPL | mean ΔNLL | mean KLD | p90 KLD | max KLD | top-1 agreement |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| english | 7.7660 | scalar1_rms | 7.8628 | 0.0124 | 0.0752 | 0.1534 | 2.2387 | 88.58% |
| english | 7.7660 | scalar2_rms | 7.8566 | 0.0116 | 0.0471 | 0.0920 | 1.6373 | 90.94% |
| english | 7.7660 | scalar_affine_row4 | 7.7538 | -0.0016 | 0.0265 | 0.0641 | 0.3964 | 92.52% |
| english | 7.7660 | additive_m16_k512 | 8.0073 | 0.0306 | 0.0973 | 0.2311 | 1.4512 | 89.37% |
| english | 7.7660 | multihash_strict_calibration_b1000m_h8 | 11.0096 | 0.3490 | 0.4037 | 0.9421 | 3.7003 | 75.20% |
| russian | 11.0922 | scalar1_rms | 10.9108 | -0.0073 | 0.1597 | 0.3278 | 4.3702 | 88.19% |
| russian | 11.0922 | scalar2_rms | 11.2516 | 0.0234 | 0.0777 | 0.1702 | 1.6757 | 90.16% |
| russian | 11.0922 | scalar_affine_row4 | 11.1562 | 0.0149 | 0.0269 | 0.0556 | 0.7961 | 93.31% |
| russian | 11.0922 | additive_m16_k512 | 11.6909 | 0.0617 | 0.2207 | 0.4600 | 5.4280 | 83.07% |
| russian | 11.0922 | multihash_strict_calibration_b1000m_h8 | 19.6105 | 0.5790 | 1.3949 | 3.9150 | 10.0895 | 53.94% |
| polish | 5.7307 | scalar1_rms | 5.8949 | 0.0282 | 0.1429 | 0.3863 | 3.6699 | 85.04% |
| polish | 5.7307 | scalar2_rms | 5.8708 | 0.0241 | 0.0532 | 0.1443 | 0.7965 | 89.76% |
| polish | 5.7307 | scalar_affine_row4 | 5.8558 | 0.0216 | 0.0333 | 0.0731 | 1.1355 | 92.91% |
| polish | 5.7307 | additive_m16_k512 | 6.3785 | 0.1071 | 0.1397 | 0.4112 | 1.9152 | 84.65% |
| polish | 5.7307 | multihash_strict_calibration_b1000m_h8 | 12.4237 | 0.7738 | 1.1227 | 3.0778 | 10.4374 | 61.02% |
| math | 2.1531 | scalar1_rms | 2.4169 | 0.1156 | 0.1860 | 0.2436 | 10.9620 | 90.55% |
| math | 2.1531 | scalar2_rms | 2.2572 | 0.0472 | 0.0691 | 0.0867 | 7.2023 | 94.09% |
| math | 2.1531 | scalar_affine_row4 | 2.1766 | 0.0109 | 0.0174 | 0.0378 | 0.6023 | 97.24% |
| math | 2.1531 | additive_m16_k512 | 2.4291 | 0.1206 | 0.1801 | 0.5037 | 4.6514 | 87.01% |
| math | 2.1531 | multihash_strict_calibration_b1000m_h8 | 3.0766 | 0.3569 | 0.3705 | 0.9805 | 8.2046 | 81.10% |
| python | 2.8057 | scalar1_rms | 2.8391 | 0.0118 | 0.0244 | 0.0704 | 0.3750 | 95.28% |
| python | 2.8057 | scalar2_rms | 2.8188 | 0.0046 | 0.0137 | 0.0475 | 0.2599 | 96.06% |
| python | 2.8057 | scalar_affine_row4 | 2.8872 | 0.0286 | 0.0116 | 0.0371 | 0.1248 | 94.09% |
| python | 2.8057 | additive_m16_k512 | 2.8294 | 0.0084 | 0.0329 | 0.1071 | 0.5723 | 91.73% |
| python | 2.8057 | multihash_strict_calibration_b1000m_h8 | 3.0332 | 0.0779 | 0.1754 | 0.5297 | 3.6157 | 87.40% |
| javascript | 1.8592 | scalar1_rms | 1.8086 | -0.0276 | 0.0729 | 0.2079 | 2.0147 | 94.88% |
| javascript | 1.8592 | scalar2_rms | 1.8244 | -0.0189 | 0.0305 | 0.0934 | 0.6024 | 96.06% |
| javascript | 1.8592 | scalar_affine_row4 | 1.8431 | -0.0087 | 0.0261 | 0.0429 | 1.0603 | 95.67% |
| javascript | 1.8592 | additive_m16_k512 | 1.9636 | 0.0546 | 0.0516 | 0.1519 | 0.8891 | 96.06% |
| javascript | 1.8592 | multihash_strict_calibration_b1000m_h8 | 1.9237 | 0.0341 | 0.2289 | 0.5529 | 5.9611 | 85.83% |
| json_tool | 1.1920 | scalar1_rms | 1.1801 | -0.0100 | 0.0037 | 0.0086 | 0.1062 | 100.00% |
| json_tool | 1.1920 | scalar2_rms | 1.1863 | -0.0048 | 0.0025 | 0.0037 | 0.1172 | 100.00% |
| json_tool | 1.1920 | scalar_affine_row4 | 1.1838 | -0.0069 | 0.0013 | 0.0022 | 0.0397 | 100.00% |
| json_tool | 1.1920 | additive_m16_k512 | 1.1796 | -0.0104 | 0.0033 | 0.0033 | 0.1472 | 100.00% |
| json_tool | 1.1920 | multihash_strict_calibration_b1000m_h8 | 1.1842 | -0.0066 | 0.0023 | 0.0043 | 0.0627 | 99.61% |

Ключевое наблюдение: additive не даёт качественного преимущества над scalar1 при почти одинаковом physical budget. На natural-language доменах он даже хуже scalar1, хотя иногда лучше на Python/JavaScript. Multi-hash имеет обманчиво маленький JSON KLD из-за повторяемых seen rows, но catastrophic на Russian/Polish/Math и существенно хуже на English/Python/JavaScript. PPL иногда немного уменьшается после quantization noise; это не улучшение модели, потому что KL и token-probability distribution изменились.

### Controlled substrate speed benchmark

| test | n_prompt | n_gen | avg tokens/s |
|---|---:|---:|---:|
| prefill | 128 | 0 | 7.155204 |
| decode | 0 | 32 | 7.0629 |

Это baseline controlled substrate speed, не compressed-format runtime и не RX570 measurement. Одна repetition без warmup; wall time benchmark 36.9 s, RSS monitor около 14.7 GiB.

## Сравнение со scalar baselines

| baseline | bytes/row | physical PLE GB | validation weighted rel-L2 | назначение |
|---|---:|---:|---:|---|
| scalar1_rms_reference | 18 | 2.880 | 0.600 | reconstruction reference |
| scalar2_rms_reference | 34 | 5.440 | 0.340 | reconstruction reference |
| scalar_affine_row4_reference | 68 | 10.880 | 0.099 | reconstruction reference |

Scalar affine row4 воспроизводит Phase 3 reconstruction около 0.099 и остаётся качественным reference, но занимает 10.880 GB только за PLE. Zstd64 Scalar4 из Phase 3 — projected 9.514 GiB с тем же decoded output; он не реализовывался заново в Phase 4. Usage-aware hybrid exact+sparse из Phase 3 prior-art был предложенным направлением, но validated implementation/results для него не найдены в разрешённых read-only ветках; ближайший Phase 3 adaptive exact-hot hybrid почти не уменьшал размер относительно zstd64 scalar4 (63.86 vs 63.85 B/row) и потому не является compact baseline. Эти references слишком велики для RAM<=2GiB, но показывают rate region, где качество ещё умеренное.

## Сравнение с Phase 3

В Phase 4 controlled probes `scalar_affine_row4` воспроизвёл Phase 3 quality region: mean/max domain KLD **0.020/0.033**, min top-1 **92.52%**. Это controlled-surrogate evidence и одновременно проверка методики patch evaluation.

1. Phase 3 `scalar_affine_row4`: 68 bytes/row, 10.133 GiB fixed layout, mean KLD примерно 0.018–0.050 по доменам. Это намного лучше любого shared candidate, но физически не решает 10GB complete-model target.
2. Phase 3 compositional ridge/ELM уже был NO-GO; Phase 4 подтверждает более general negative result: shared additive dictionaries тоже не дают enough fine-grained row information при 8–20 bytes/row.
3. Phase 3 frequency/exact retention провалился из-за 84% singleton heldout rows. Phase 4 multi-hash подтверждает related problem: compact shared representations либо запоминают calibration, либо разрушаются collisions/unseen rows.
4. Phase 3 structural expert compression лучший strict-size E128 имел mean PPL ratio 1.840 и сам по себе был NO-GO. Даже гипотетически идеальный 1GB PLE дал бы около 10.214GB core+PLE до runtime metadata и не исправил бы E128 quality; E160 quality лучше, но core уже 10.795GB без PLE.
5. Текущий controlled surrogate core IQ3_XXS занимает 15.538GB, а BF16 PLE artifact — 40.961GB. Поэтому PLE-only compression никогда не смешивается здесь с complete-model size: все таблицы выше являются PLE-only.

## Gate evaluation

| gate | result | quantitative reason |
|---|---|---|
| S1 reconstruction | FAIL | best size-compliant weighted rel-L2 0.606 > 0.33; unseen 0.688 > 0.50 |
| E1 strong end-to-end | FAIL | additive max domain KLD 0.221 > 0.05; mean 0.104 > 0.03 |
| E2 limited positive vs scalar1 | FAIL | additive/scalar1 mean-KLD ratio 1.091 > 0.5; additive не лучше по max domain и/или top-1 |
| multi-hash quality | FAIL | unseen mean error около 1.01; scaled collisions validation error 0.964–0.979; end-to-end max KLD 1.395 |
| random access | PASS technically, insufficient | bounded random access реализован, но quality fail делает это бесполезным |

Плановое отклонение: хотя ни один candidate не прошёл Gate S1, bounded end-to-end runs всё же были выполнены как negative confirmation и для прямого сравнения со scalar baselines. Это не смягчает gates: end-to-end подтвердил NO-GO.

## Опровергнутые гипотезы

1. **Additive shared codebooks могут заменить per-row scalar information при 8–20 bytes/row** — опровергнуто в проверенном bounded post-hoc screen: reconstruction и end-to-end quality недостаточны.
2. **Reduced-width neural decoder может восстановить missing row detail из compact latent** — не подтверждено для m=1/2/4; улучшение меньше 0.004 weighted relative error.
3. **Deterministic multi-hash shared tables обобщаются на unseen n-grams** — опровергнуто: unseen error около 1.0, то есть реконструкция не лучше нулевой по относительной норме.
4. **Маленькая calibration error означает малую full-table error** — опровергнуто collision-scaled diagnostic.
5. **Reconstruction L2 достаточен для выбора codec** — снова опровергнуто: scalar1 и additive имеют похожий weighted rel-L2 около 0.6, но domain KLD различается; поэтому нужен PPL/KL.

## Что может заслуживать продолжения

Только training-aware направления, а не текущий post-hoc codec:

- end-to-end fine-tuning shared representation вместе с downstream weights на высококачественном teacher;
- learned transform/sparse coding с downstream Jacobian или distillation objective, а не plain L2;
- значительно большие offline codebooks и non-greedy additive optimization как контрольный эксперимент, но текущий margin до gate слишком велик, чтобы считать это приоритетом.
- вне shared-representation scope scalar2 выглядит как полезная reference point для future entropy/mixed-precision work: mean/max domain KLD 0.042/0.078 при 5.440GB. Это не GO — размер всё ещё слишком велик, substrate surrogate и max KLD выше strict gate — но показывает, что functional quality может быть лучше, чем предсказывает raw relative L2.

Не рекомендуется продолжать deterministic multi-hash без per-row correction: collisions и unseen rows являются структурной проблемой, а добавление per-row metadata уничтожает size advantage.

## Точные ограничения

1. Нет full BF16 teacher inference; controlled runtime использует IQ3_XXS core.
2. Calibration union только 78,783 unique rows; это bounded screen, не full-table training.
3. Additive full artifact не сериализован на все 160M rows; physical size — exact projected accounting, а packed roundtrip проверен на validation rows.
4. Multi-hash strict artifact сериализован полностью для 1GB/H8, но strict training является collision-optimistic; collision-scaled diagnostic — не deployable artifact.
5. Integrated compressed-runtime prefill/decode speed не измерялся, потому что compressed formats не встроены в llama.cpp; patch evaluation materializes BF16 rows. Поэтому model loading time, peak RSS и wall time относятся к surrogate substrate, а не к production compressed runtime.
6. Long-context evaluation не выполнялась: корректный BF16 long-context baseline недоступен, а короткий controlled screen уже даёт NO-GO.
7. Nucleus top-p agreement отдельно не доступен в использованном llama.cpp output; top-1 agreement измерен.
8. RX570/Polaris performance не оценивалась; все measurements относятся к Devin Cloud CPU VM.

## Воспроизведение

Из корня repository на ветке `devin/phase4-ple-shared`:

```bash
python3 experiments/phase4/ple_shared/verify_teacher.py
python3 experiments/phase4/ple_shared/build_dataset.py
python3 experiments/phase4/ple_shared/eval_scalar_baselines.py
python3 experiments/phase4/ple_shared/train_additive.py
python3 experiments/phase4/ple_shared/train_corrective.py --latents 1,2,4
python3 experiments/phase4/ple_shared/consolidate_corrective.py
python3 experiments/phase4/ple_shared/train_multihash.py
python3 experiments/phase4/ple_shared/train_multihash.py --scale-slots-to-train-rows --label collision_scaled
python3 experiments/phase4/ple_shared/benchmark_multihash_runtime.py
python3 experiments/phase4/ple_shared/build_multihash_artifact.py
python3 experiments/phase4/ple_shared/run_endtoend_suite.py
python3 experiments/phase4/ple_shared/make_final_results.py
python3 experiments/phase4/ple_shared/write_decision.py
PYTHONPATH=src python3 -m pytest -q
```

Primary seed: `20261209`. Pinned model revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Все команды CPU-only; scripts explicitly set `CUDA_VISIBLE_DEVICES=""` там, где используется torch.

## Итоговый ответ

**NO-GO.** Shared compositional representations в проверенном post-hoc виде не позволяют отказаться от independent PLE row storage без разрушения quality. Они technically поддерживают bounded random access и существенно уменьшают physical storage, но качество либо хуже/не лучше scalar1 при том же бюджете, либо катастрофично из-за unseen rows и collisions. Единственное разумное продолжение — training-aware compression с downstream adaptation; текущий путь post-hoc shared dictionaries/multi-hash не является основой для production runtime.
