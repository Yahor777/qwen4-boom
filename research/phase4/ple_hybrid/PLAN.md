# PHASE 4 Agent 3 PLAN — usage-aware hybrid PLE compression

## Область исследования

Вопрос: можно ли сохранить небольшую долю важных PLE rows точно, а остальные rows восстанавливать через не более чем три sparse coefficients над shared reference rows так, чтобы при physical size ниже Scalar1 (18 bytes/row) получить лучший quality/bytes trade-off?

Это research screen, не production implementation. Branch: `devin/phase4-ple-hybrid`, base: `devin/phase2c-sensitivity-codec`. `main` не изменяется. Ветки Phase 3 используются только как read-only источники результатов.

## Зафиксированные ограничения

- Исходная модель: `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Полный BF16 checkpoint не скачивается.
- Используются HTTP range reads и локальный cache не более 2 GiB.
- Calibration используется для selection/fitting. Heldout используется только для evaluation.
- Validation/test не используются для выбора exact rows, reference rows, coefficient widths, thresholds или weights.
- PLE hash semantics не изменяются. Каждая row остается независимо адресуемой.
- Метрики помечаются как MEASURED / PROJECTED / ANALYTICAL / SURROGATE. Ни один row-level или surrogate результат не называется end-to-end validation.

## Доступность teacher checkpoint

На этой машине нет ни BF16 teacher checkpoint, ни ранее использованного IQ3_XXS runtime artifact, ни llama.cpp build. Полный BF16 checkpoint (~105.842 GiB) нельзя скачивать без отдельного согласования, а ранее использованный compressed core (~15.5 GiB) также превышает cache budget и не является BF16 teacher. Поэтому end-to-end PPL/KL для нового hybrid candidate в этой сессии заранее классифицируется как **BLOCKED**, если feasibility screen не даст отдельного основания запросить ресурсы. Ранее измеренные Phase 2C/Phase 3 end-to-end baselines используются только как read-only сравнение и не переприсваиваются hybrid.

## Домены и splits

Минимальные домены: English, Russian, Polish, Math, Python, JavaScript, structured JSON/tool. Для English используется deterministic WikiText-2 probe по процедуре Phase 3 (`ggml-org/ci` `wikitext-2-raw-v1.zip`, первые 2048 tokenizer tokens). Для остальных доменов используются уже имеющиеся `data/phase2b/*_2048.txt`.

Split фиксирован заранее и совпадает с Phase 3: первая половина символов — calibration, вторая — heldout. Tokenizer pinned revision. Dataset hashes записываются в manifest. Calibration/heldout row lookup ids вычисляются точной hash функцией PLE из `experiments/ngram_trace_analysis.py`.

## Selection algorithm без tuning на heldout

Exact-row score фиксируется до эксперимента:

`score = 0.40*sensitivity_percentile + 0.30*log_frequency_scaled + 0.20*domain_breadth + 0.10*local_density_percentile`

- `sensitivity` — projection-energy row norm через реальные `key_proj`/`value_proj` Gram matrices;
- `frequency` — calibration lookup count;
- `domain_breadth` — число calibration domains, где row встречается;
- `local_density` — обратная distance-to-nearest-neighbor статистика в calibration/random reference sample, как proxy способности row служить локальным representative.

Веса не подбираются по heldout. Это не claimed optimal algorithm, а fixed feasibility screen. Thresholds оцениваются на calibration/random reference sample, не на heldout.

## Physical format и exact byte accounting

Target layout для hybrid candidate:

1. header с magic/version/width/row count/reference count/flags;
2. bitmap exact rows: `(TOTAL_ROWS+7)//8` bytes;
3. sorted exact row ids optional alternative только если дешевле bitmap;
4. exact BF16 row payload: `256*fraction*TOTAL_ROWS` bytes;
5. shared reference dictionary: `R*256` bytes;
6. для каждой non-exact row fixed `k` reference indices по `ceil(log2(R)/8)` bytes и `k` BF16 coefficients по 2 bytes;
7. fixed stride и alignment padding учитываются отдельно; full-table decompress не требуется.

Для `R=65536`, index width = 2 bytes, coefficient width = 2 bytes. При f=1% physical average до alignment:

- k=1: `2.56 + 0.125 + 0.105 + 4` ≈ 6.79 bytes/row;
- k=2: ≈ 10.79 bytes/row;
- k=3: ≈ 14.79 bytes/row.

Это оставляет место для metadata/alignment ниже 18 bytes/row. Для f=10% k=3 уже не является low-size candidate.

## Experiments

A. Exact retention fractions 0.1%, 1%, 10% с fixed combined score. Измеряется exact-hit rate на heldout и reconstruction quality только для exact rows/nonexact rows отдельно.

B. Sparse reconstruction для nonexact rows:

- nearest-neighbor k=1/2/3 с fixed uniform coefficients;
- locally linear least-squares k=1/2/3 с BF16-rounded coefficients;
- reference dictionaries: calibration-selected и split-independent random/block dictionaries; random references не фильтруются по heldout, потому что такая фильтрация сама использовала бы evaluation split; overlap измеряется и аудируется как random-coverage statistic;
- scaling screen по размеру dictionary для оценки того, является ли failure просто следствием малого sample.

C. Hybrid combinations exact fraction × k. Основной gate candidate: `f=1%, k<=3`.

Baselines: BF16, Scalar1 Lloyd/RMS 18 bytes/row, Scalar2 34 bytes/row, scalar affine row4 68 bytes/row, zstd64 scalar4 projection 63.85 bytes/row. Там, где Phase 3 использует другое scalar naming, используется физический bytes/row, а не только имя.

## Pre-registered feasibility gate

Так как end-to-end teacher недоступен, row/projection screen является necessary-but-not-sufficient условием:

1. **GO для запроса end-to-end resources** только если `f=1%, k=3` имеет physical size `<18 bytes/row` и projection-relative error не хуже Scalar1 Lloyd/RMS одновременно по:
   - frequency-weighted mean;
   - unseen-calibration rows;
   - singleton heldout rows;
   - худшему domain-specific mean среди English/Russian/Polish/Math/Python/JavaScript/JSON.
2. **NO-GO для scaling**, если hybrid хуже Scalar1 хотя бы по одному из этих критических strata или не помещается в physical byte budget.
3. Даже при прохождении gate результат остается **INCONCLUSIVE**, пока нет heldout end-to-end NLL/PPL/KL против корректного baseline.
4. Победа над Scalar1 не объявляется только по row-level/proxy metrics.

## End-to-end metrics, если resources станут доступны

Для каждого candidate потребуются per-domain NLL/PPL, mean/median/p90/max token KL, delta log-probability, top-1/top-p agreement, physical bytes, peak RSS/VRAM, loading time, prefill/decode tok/s и random-access latency. Использовать одинаковые tokenizer, prompts, chunk boundaries и evaluation methodology для baseline и compressed variant. До наличия корректного teacher/runtime эти поля будут `BLOCKED`, а не surrogate-estimated.


## Resource isolation requirement

Phase 4 has only four parallel agents and one GPU slot. This task is executed **CPU-only**. No GPU process is started, no GPU job is requested, and no large-scale training is run before this bounded feasibility screen. Even a positive row-level screen cannot be declared GO without separate end-to-end quality evidence.

## Independent audit requirements

The final artifacts include an independent consistency audit that checks: calibration/heldout split hashes, use of the manifest reference-generation parameters, non-empty target reference dictionary, exact physical byte recomputation, valid evidence labels, absence of mislabeled end-to-end metrics, non-empty raw row-level measurements, seed/revision pinning and reproduction commands. Exact rows may overlap heldout when they were selected because of calibration frequency/sensitivity; overlap itself is not leakage. Random reference blocks must be split-independent rather than filtered to zero heldout overlap: filtering by heldout would itself be validation leakage. Their overlap is measured and compared with the random-coverage expectation.

## Планируемые outputs

- `experiments/phase4/ple_hybrid/` — reproducible scripts и C decode benchmark;
- `results/phase4/ple_hybrid/` — manifest, raw row-level CSV, aggregate CSV/JSON, latency results;
- `research/phase4/ple_hybrid/DECISION.md` — численный verdict, сравнение с Phase 3, опровергнутые гипотезы, GO/NO-GO/INCONCLUSIVE и точные команды воспроизведения.
