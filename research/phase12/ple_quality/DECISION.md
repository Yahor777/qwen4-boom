# Phase 12 — PLE quality-first breakthrough: DECISION

## Вердикт

**NO-GO для quality-first compact PLE в пределах ≤10GB complete model.** Реальная граница качества теперь измерена лучше, но она показывает противоположное breakthrough: форматы с малой локальной функциональной ошибкой физически слишком велики, компактный uniform PVQ17 не имеет downstream proof и уже провалил intermediate local gate, а ближайший measured Scalar1 surrogate катастрофически проваливает KLD. End-to-end GO не заявляется.

## Измеренная size→quality граница

| codec | exact direct PLE bytes | validation output mean | unseen mean | downstream evidence |
|---|---:|---:|---:|---|
| BF16 exact | 40,960,819,200 | 0.000000 | 0.000000 | reference; controlled surrogate KLD≈8.69e-7 |
| GGUF Q8_0 | 21,760,446,464 | 0.003448 | 0.003509 | controlled KLD NOT_MEASURED |
| GGUF IQ4_NL | 11,520,262,144 | 0.049125 | 0.050092 | WikiText validation PPL 4.4142 vs BF16 4.4655, narrow/noisy |
| GGUF Q4_0 | 11,520,262,144 | 0.055479 | 0.056609 | controlled KLD NOT_MEASURED |
| scalar Lloyd4 RMS | 10,560,311,296 | 0.062461 | 0.063672 | controlled KLD NOT_MEASURED |
| scalar Lloyd3 RMS | 8,000,266,240 | 0.119774 | 0.121985 | controlled KLD NOT_MEASURED |
| scalar Lloyd2 RMS | 5,440,196,608 | 0.225580 | 0.229172 | WikiText validation/heldout PPL 4.5161/7.5805 vs BF16 4.4655/7.4901 |
| PVQ33 H33 | 5,281,255,424 | 0.203177 | 0.218247 | controlled KLD NOT_MEASURED |
| scalar Lloyd1 RMS | 2,880,155,648 | 0.426284 | 0.430549 | controlled surrogate mean-domain KLD **0.099275** (ALL-token micro **0.081655**), worst-domain **0.196873**, PPL ratio **1.012420**; WikiText validation/heldout PPL 4.5926/7.7626 |
| **uniform PVQ17** | **2,721,198,080** | **0.373953** | **0.398287** | controlled downstream KLD/PPL **NOT_MEASURED**; local intermediate gate failed in Phase10/11 |
| PVQ13 L13 | 2,080,407,552 | 0.454993 | 0.471766 | controlled KLD NOT_MEASURED |
| PVQ9 X9 | 1,440,198,656 | 0.559258 | 0.574012 | controlled KLD NOT_MEASURED |

Это не просто Value-vector error: метрика output mean вычислена через exact decomposed PLE forward (key projection, gate, grouped normalization и causal convolution) на bounded real teacher activations. Но downstream KLD/PPL заполнены только там, где существуют реальные прошлые measurements. Отсутствующие ячейки не экстраполировались. Byte column — exact custom direct-layout projection; external HF GGUF metadata даёт фактические ngram-only sizes **40,960,917,696** BF16 и **21,760,487,616** Q8_0 bytes. IQ4_NL quantization здесь — GGUF-compatible Python numerical reference, не bit-certified against llama.cpp.

Multilingual rows действительно хуже compact formats: для uniform PVQ17 validation output mean Russian/Polish **0.408345/0.404108** против English **0.379406**; для scalar2 — **0.236387/0.235171** против English **0.227611**. Поэтому rare multilingual evidence explicitly included in `PLE_QUALITY_CURVE.csv`/`PLE_PARETO.csv`, но не использовалась для fitting.

## Budget tradeoff

При RC1 non-PLE components **7,224,631,632 bytes** доступный PLE budget до decimal 10GB равен **2,775,368,368 bytes**. Uniform PVQ17 занимает **2,721,198,080 bytes** и оставляет только **54,170,288 bytes** margin, но не quality-approved: downstream не измерен, а local intermediate gate провален. `scalar_lloyd2_rms` требует **5,440,196,608 bytes** PLE и даёт complete projection **12,664,828,240 bytes**, то есть **2,664,828,240 bytes over 10GB**. Ближайший более качественный custom intermediate `uniform_pvq33_h33` занимает **5,281,255,424 bytes** PLE и даёт complete projection **12,505,887,056 bytes** (**2,505,887,056 over**), но validation output mean всё ещё **0.203177**; scalar3 при **8,000,266,240 bytes** PLE даёт complete projection **15,224,897,872 bytes**. IQ4_NL/Q4 требуют **11.52GB только для PLE**, Q8 — **21.76GB**. Поэтому качественные high-rate форматы нельзя честно назвать путём к ≤10GB без новых breakthrough вне PLE.

## Обратимая компрессия

Реальные block-zstd archives с exact roundtrip были построены для bounded rows; дополнительно измерены frozen stratified random rows (1024/head), чтобы не переоценивать compressibility из-за frequency-selected teacher rows.

Ключевые random-row ratios block256:

| quantized representation | zstd/raw ratio | вывод |
|---|---:|---|
| PVQ17 M17 | **1.0023** | нет savings; high-entropy indices |
| scalar Lloyd2 | 0.9675 | около3.2% payload savings до index overhead |
| scalar Lloyd4 | 0.9577 | около4.2% |
| Q4_0 | 0.9541 | около4.6% |
| IQ4_NL | 0.9848 | около1.5% |
| Q8_0 | 0.9669 | около3.3% |
| BF16 exact | 0.7795 | большой ratio, но итог всё равно около32GB |

Exact duplicate rows negligible: например PVQ17 имеет только59 duplicate payloads из43,024 bounded rows. Codeword entropy почти максимальна: PVQ17 **7.9996/8 bits**, scalar2 **1.915/2**, Q4 **3.775/4**, Q8 **7.692/8**. Exact row dictionary with indices занимает **1.058–1.116×** raw payload для compact formats, то есть compact dictionary не даёт savings. XOR/delta encoding ухудшает compression почти во всех quantized formats. Frequency-biased bounded PVQ17 показывал ratio0.937, но random-row PVQ17 ratio≥1.0 доказывает, что это нельзя использовать как full-table estimate.

Даже если использовать random-row ratios и не считать row-id/head arrays в canonically ordered full table, block256 scaling estimates остаются не breakthrough: PVQ17 **2,771,203,268 bytes** против raw projection **2,721,198,080**, scalar2 **5,290,197,938** против **5,440,196,608**, Q4 **11,010,256,530** против **11,520,262,144**. То есть после random-access index overhead savings либо отрицательные, либо порядка3–5%, а compact formats всё равно не решают quality/size conflict. **Направление lossless compression закрыто для значимого breakthrough.**

## Lookup/access

CPU bounded benchmark показывает, что uncompressed mmap row fetch около **1.34–6.53µs/row** в Python reference. Для практически relevant formats block64/block256 zstd random access: PVQ17 **3.67/4.17µs**, scalar2 **6.57/11.41µs**, IQ4 **10.88/33.23µs**, Q8 **13.94/59.82µs**. Но эти compressed reads не дают meaningful savings, поэтому более relevant operational accounting — uncompressed mmap plus decode: uniform PVQ17 **61.89µs/row**, worst measured codec `scalar_lloyd4_rms` **127.95µs/row**, то есть около7,816 rows/s даже в serial Python reference. Это всё ещё примерно4.9× выше1600 rows/s, необходимых для100 tok/s при16 rows/token. Hot cache capacity4096 дал только **8.79%** hit rate на validation stream, поэтому cache не следует считать гарантированным latency fix. PLE lookup не является главным bottleneck при таком conservative accounting; main cost — physical storage size и downstream quality, хотя production kernel всё равно должен быть оптимизирован. mmap/CPU lazy loading не является compression и не уменьшает total physical model size.

## Adaptive representation

Новый row-level adaptive screen не повторяет failed Phase11 per-head equal-byte allocation. Он тестировал binary X9/H33, L13/H33 и three-level L13/M17/H33/X9/M17/H33 с calibration frequency, calibration causal head weights, row-local encoding gain и calibration-Gram metric gain. Все варианты проиграли uniform PVQ17 при exact conservative byte accounting:

- лучший valid близкий вариант `l13_m17_h33_d10 + causal_head_frequency_gain`: output mean **0.375540** против uniform **0.373953**, unseen **0.406456** против **0.398287**;
- лучший binary `L13/H33` selector `causal_head_gain`: **0.406026** output mean, всё ещё хуже uniform;
- лучший binary X9/H33 selector `causal_head_metric_gain`: **0.437424** output mean;
- frequency-only и own-error selectors заметно хуже и вредят unseen rows; Gram-metric gain иногда немного улучшает causal allocation, но не меняет ordering против uniform.

Следовательно adaptive allocation **не показал реального выигрыша относительно uniform baseline** и не должен тратить GPU.

## Финальное решение

1. Передать Agent1/Agent4 **uniform PVQ17** как лучший compact candidate и **scalar_lloyd2_rms** как quality control.
2. Не объявлять GO: PVQ17 downstream KLD/PPL **не измерены**, а его intermediate local gate провален; ближайший Scalar1 surrogate имеет controlled mean-domain/worst-domain KLD **0.099275/0.196873** хуже gates0.03/0.05. Scalar2 over budget и тоже не имеет controlled multi-domain KLD.
3. Приоритет GPU — измерить high-rate quality curve (Q8/IQ4/Q4/scalar4/scalar3/scalar2/H33), а не множество failed codecs.
4. Не повторять e16 adapter: новых информативных student hidden/logit данных нет, а старый результат был только1.42% local improvement.
5. Если quality-first модель требует >2.7GB PLE, это надо решать как explicit cross-component budget tradeoff с Agent1/Agent2, а не скрывать в PLE accounting.

Основные машинные данные: `PLE_QUALITY_CURVE.csv`, `PLE_PARETO.csv`, `LOSSLESS_COMPRESSION_AUDIT.csv`, `LOOKUP_BENCHMARK.csv`, `PLE_CANDIDATE.json`, `GPU_TASKS.json`.
