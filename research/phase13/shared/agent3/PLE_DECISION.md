# Phase13 Agent3 — решение по новой PLE архитектуре CP/Trellis

## Короткий вердикт

**NO-GO для release/quality claim сейчас; POSITIVE LOCAL SIGNAL для CP/Trellis + small learned denoiser; ENGINEERING GO для bounded component handoff.**

CP/Trellis — первая в Phase13 representation family, которая на реальных BF16 rows измеримо улучшает quality/size frontier относительно PVQ. Основной compact candidate теперь hybrid `cp1p0_s3_mlp_exact_exceptions_allcal`: complete grouped CPS3 fallback effective **16.375236 bytes/row** плюс22,614 exact-BF16 calibration-observed exceptions (5,883,736 bytes), итого effective **16.412009 bytes/row**. Он уменьшает bounded exact-operator validation output mean с `0.373953` у PVQ17 до `0.291586`, majority-unseen до `0.355965`, worst-domain до `0.362768`. При этом он всё ещё занимает меньше bytes, чем17B PVQ17, и fallback покрывает every valid row. Однако downstream KLD/PPL/generation не измерены, semantic full-table artifact не построен, а статистическая мощность bounded corpus ограничена. Поэтому это не GO и не доказательство сохранения интеллекта.

## Что доказано измерением

### 1. CP/Trellis воспроизведён независимо

MEASURED/implemented:

- deterministic Gaussian HYB codebook `float32[512,2]`, expanded to65536 states;
- bitshift state `L=16`, two values per trellis step;
- two-pass tail-biting Viterbi;
- independent row bitstreams;
- norm-restoring scales;
- exact random access;
- Python reference и native C++ decoder совпадают;
- sparse bounded container roundtrip first64 rows: `0` mismatches;
- native CPMLP13 vs torch max abs diff on test rows `1.1920928955078125e-07`.

Source diagnostic (`CP_SOURCE_STATS.json`) подтверждает, почему Gaussian trellis разумен как hypothesis: normalized row coordinate std около1, excess kurtosis около`-0.048`, adjacent correlation около`-0.00114`. Это не proof of quality, только source-model sanity check.

### 2. CP2 превосходит PVQ33 equal-byte без adapter

MEASURED bounded exact-operator validation:

| codec | bytes/row | output mean | majority-unseen | worst-domain |
|---|---:|---:|---:|---:|
| PVQ33/H33 | 33 | 0.203177 | 0.218247 | 0.225592 |
| CP2 log8 | 33 | 0.175310 | 0.178928 | 0.184407 |
| CP2+MLP | 33 | 0.172855 | 0.176453 | 0.182149 |

Paired document-level CP2+MLP minus PVQ33: `-0.030323`, t95 CI `[-0.047290,-0.013355]`; majority-unseen `-0.039676`, CI `[-0.046402,-0.032950]`. CI вычислены только по 7 short validation documents, поэтому это не high-power evidence.

### 3. Compact CPS3+MLP — первый local-positive sub-17B candidate

MEASURED bounded exact-operator validation:

| codec | bytes/row | output mean | majority-unseen | worst-domain |
|---|---:|---:|---:|---:|
| PVQ17/M17 | 17 | 0.373953 | 0.398287 | 0.408345 |
| CP1 log8 base | 17 | 0.378778 | 0.386607 | 0.400364 |
| CP1+MLP | 17 | 0.350286 | 0.358014 | 0.368828 |
| **CPS3+functional-warm MLP** | **16.375236 effective** | **0.343735** | **0.356147** | **0.367851** |

Paired CPS3+MLP minus PVQ17:

- all positions `-0.030218`, t95 CI `[-0.047841,-0.012594]`;
- majority-unseen `-0.041192`, t95 CI `[-0.046424,-0.035960]`.

Interpretation: improvement устойчиво в этом bounded paired test и для all positions, и для majority-unseen; однако CI вычислены только по7 short validation documents. Это не downstream evidence.

MLP denoiser добавляет только136,720 bytes raw shared decoder parameters. В grouped CPS3 direct layout после 4096-byte alignment no-exception fallback total: **2,620,235,776 bytes**. Coordinated Phase13 projection использует Agent1 recipe ledger `7,263,259,232` bytes (core excl MTP + PR49 packed experts + vision + DFlash2 + metadata): fallback complete **9,883,495,008 bytes**, margin **116,504,992 bytes**. После добавления5,883,736-byte exact exception sidecar hybrid physical PLE component **2,626,119,512 bytes**, complete projection **9,889,378,744 bytes**, margin **110,621,256 bytes**. Это physical byte feasibility projection, not integrated artifact и не quality approval. По сравнению с PVQ17 theoretical recipe Agent1 margin увеличивается с **16,679,840** до **110,621,256** bytes.

### 4. Scale compression nearly free

MEASURED: bf16 scale vs log8 scale меняет output error очень слабо. Пример CP1: `0.378391` bf16 scale против `0.378778` log8; CP2: `0.175010` против `0.175310`. BF16-RNE rounding final output также nearly neutral: CP1+MLP output `0.350286` float32 vs `0.350286` BF16-rounded; CP2+MLP `0.172855` vs `0.172856`.

Новое важное улучшение: calibration-only exact integer-center 3-bit scale table `[29,32,33,34,35,36,39,44]` уменьшает scale storage с8 до3 bits/row. До denoiser output mean немного ухудшается (`0.378778` → около`0.37949`), но после calibration-only MLP adaptation разница почти исчезает: CP1+MLP `0.350286` против CPS3+MLP `0.350442`; majority-unseen `0.358014` против `0.358288`. Это measured local tradeoff, не validation-fitted scale tuning.

### 5. Functional distortion training улучшает compact decoder

Coordinate-only MLP имел validation output `0.350442`, majority-unseen `0.358288`, worst-domain `0.369059`. Production decoder — минимальное a-priori изменение уже выбранного calibration-only coordinate decoder: тот же architecture/byte cost, затем exact-operator functional fine-tune только на calibration sequences. Это не validation-fitted retraining и не hyperparameter sweep: epochs/lr/architecture зафиксированы заранее, validation/test не использовались в training или подборе; zero-init вариант сохранён только как ablation. Measured validation confirmation: output `0.343735`, majority-unseen `0.356147`, worst-domain `0.367851`; calibration output `0.345775`. Row-only relL2 немного ухудшается (`0.526` → `0.536`), что подтверждает необходимость downstream проверки, а не только coordinate metrics. Coordinate-only raw decoder сохранён как `cp1p0_s3_coordinate_mlp_denoiser.cpmlp13` ablation; одновременно в release включается только один decoder.

### 6. Calibration-only exact exceptions используют свободный margin без удаления fallback

После перехода на CPS3 у compact path появился margin около116MB. Новый sidecar `PLEEXC13` сохраняет exact BF16 rows для всех22,614 canonical row ids, наблюдавшихся в calibration split. Это не frequency threshold tuned on validation: правило — все calibration-observed rows; validation coverage/quality являются diagnostics only. Physical artifact size **5,883,736 bytes** = header4096 + exact BF16 payload + sorted uint32 row ids. Все22,614 stored rows bit-verified против pinned canonical GGUF (`0` mismatches); roundtrip также`0` mismatches.

Measured bounded validation для hybrid:

| codec | effective bytes/row | output mean | majority-unseen | worst-domain |
|---|---:|---:|---:|---:|
| CPS3+functional-warm fallback | 16.375236 | 0.343735 | 0.356147 | 0.367851 |
| **fallback+exact exceptions** | **16.412009** | **0.291586** | **0.355965** | **0.362768** |

Paired exception benefit over no-exception fallback: all positions `-0.052149`, CI `[-0.140411,+0.036112]`; все7 validation documents отрицательны, но CI wide because one JSON/tool document dominates. Majority-unseen difference только `-0.000407`, CI `[-0.001081,+0.000268]`: exceptions не решают truly unseen generalization. Validation access coverage diagnostic `0.177037`; real-world coverage NOT_MEASURED. Это всё ещё legitimate compositional-memory candidate C, потому что fallback complete и collision semantics canonical row-id exact.

### 7. Lookup decode не является главным compute bottleneck

MEASURED native mmap random row decode on bounded artifacts:

- CP1 base cold p50/p95 `304/390 ns`, warm `233/255 ns`;
- CP1+MLP cold p50/p95 `3058/3333 ns`, warm `3038/3138 ns`;
- CPS3+functional-warm MLP cold p50/p95 около`2.9/3.2 µs`, warm около`2.6–2.9/3.0–3.2 µs` across repeated runs;
- CP2+MLP cold p50/p95 `3143/3615 ns`.

Production-sized paging diagnostic с repeated payload content:

- CP1 cold mean/p50/p95 около `206/203/368 µs`, warm mean `0.48 µs`;
- CP2 cold mean/p50/p95 около `214/207/291 µs`, warm mean `0.66 µs`;
- CPS3 base cold mean/p50/p95 около `204/204/363 µs`, warm mean `0.45 µs`;
- CPS3+MLP cold mean/p50/p95 около `205/207/306 µs`, warm mean `3.18 µs`.

Это значит: decode arithmetic быстрый, но cold random storage/page amplification может ограничивать 100+tok/s на 100MB/s SSD без cache/prefetch. Windows target speed не измерен.

## Координация с Agent4 PR50

Agent4 [PR #50](https://github.com/Yahor777/qwen4-boom/pull/50) уже измерил equal-byte PVQ17/M17 control в controlled teacher-forced external replacement surrogate: mean-domain KLD **0.376086**, worst-domain KLD **1.191137**, pooled PPL ratio **1.263734**, top1 **0.834174**. Это catastrophic quality fail и не integrated packed codec/full-BF16 parity evidence. Toy generation проходил несмотря на catastrophic KLD, поэтому generation spot-check не является quality proof. CP/CPS3 candidates в этом PR50 **не измерялись**: их downstream остаётся `NOT_MEASURED`. Этот external control result усиливает NO-GO: local improvement CPS3 над PVQ17 нельзя экстраполировать в качество без direct measurement.

Дополнительный boundary из PR50: even quality-passing point-estimate IQ4_NL PLE table занимает **11,520,258,048 bytes** до core/runtime overhead, а Scalar4 **10,560,236,544 bytes** уже quality-fail (`0.032956/0.059622`). Следовательно simple same-rate/high-rate PLE path не имеет подтверждённого quality-size intersection; CP/Trellis остаётся отдельной unproven hypothesis.

## Negative/closed results

### Metric-whitened CP — закрыт в текущей форме

Calibration-derived joint key+value Gram whitening не улучшает CP:

- CP1 baseline output `0.378778`; metric variants `0.381508–0.383507`;
- CP2 baseline `0.175310`; metric variants `0.176614–0.177096`.

Вывод: full-row inverse Cholesky whitening под joint K/V metric не дает functional gain для this data/representation. Семейство в текущей форме закрыто (`CP_METRIC_TRELLIS_PARETO.csv`).

### Compositional learned n-gram memory — NO-GO

MEASURED bounded validation access-level reconstruction:

- mean-head fallback row relL2 `0.981118`;
- hashcomp16 `0.998049`;
- hashcomp32 `1.013601`;
- token embedding upper bound `1.042169`;
- unseen mixed/row metrics ещё хуже;
- hashcomp32 exact-operator functional output mean `0.780072`.

Exact sparse memory keyed by canonical rows preserves collision semantics, но validation hit fraction только `0.177037`; unseen rows получают fallback. Даже upper-bound token composition не обобщается на unseen ngrams. Поэтому learned compositional n-gram memory как replacement for PLE table закрыт. Это не означает, что exact sparse exceptions бесполезны вообще, но они не являются universal compact representation.

### Recovery/adaptation — limited positive signal, не решение

Corrected PR47 handoff layer10:

- no recovery validation relL2 `1.303678`, endpoint `1.264905`;
- tiny diagonal affine correction validation `0.927363`, endpoint `0.893116`;
- learning curve monotone: train128 validation `0.992937` → train2048 `0.927363`;
- full ridge overfits: calibration `0.509625`, validation `1.160424`;
- full xy ridge catastrophically overfits validation `2.593460`;
- rank64/MLP64 validation около `1.32–1.35`, не лучше baseline meaningful.

Вывод: есть positive signal только для очень малого diagonal affine correction, но absolute reconstruction error остается high и downstream/final logits отсутствуют. Это кандидат для joint Agent4/Agent2 investigation, не self-contained fix.

## Resource blocker

Full semantic CP table encoding remains the main implementation blocker, но input-availability blocker снят:

- canonical BF16 GGUF table downloaded and verified: size **40,960,917,696 bytes**, SHA256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, row data offset192;
- first256 teacher rows match GGUF BF16 bits exactly;
- stratified65536-row sample has no zero or exact duplicate rows, so duplicate/zero-row skipping не решает encoding cost;
- optimized exact-output CP1 streaming encoder measured **2135 rows/s** on first4096 canonical rows using8 VM cores; direct encode median **1858 rows/s**;
- valid rows160,003,086; linear projection около**21–24 часов**8-core CPU time, вместо около12 суток у раннего unoptimized pilot.

Streaming encoder/builder implemented and tested on bounded streams, with atomic chunk checkpoint/resume for long-running production encoding. Добавлен batched exact PyTorch Viterbi backend для GPU preparation; CPU small-stream output совпадает bitwise с native, но CUDA throughput NOT_MEASURED. Full semantic artifact не создан в этой session. Это не decode/runtime blocker: lookup decode быстрый. Нужен GPU preparation job по очереди Agent4, scheduled CPU job или distributed CPU. До этого доступен exactly bounded artifact + correct direct projection.

## Decision

1. **Передать Agent1/Agent4 compact hybrid candidate CPS3+MLP+exact exceptions и high-rate reference CP2+MLP.**
2. **Не заявлять GO**, пока Agent4 не измерит KLD/PPL/generation самого CPS3/CP candidate; equal-byte PVQ17 control уже catastrophic в PR50 и не может служить evidence качества кандидата.
3. **Не удалять original PLE semantics**: hash, collision behavior, row identity и valid inventory обязательны.
4. **Не продолжать compositional learned n-gram memory** в текущей форме: measured NO-GO.
5. **Не повторять full-rank/high-capacity recovery overfitting**; если продолжать joint adaptation, начинать с tiny diag affine под controlled downstream objective.
6. **Следующий critical path**: full-table encoding preparation + controlled downstream evaluation, а не новые похожие codecs.

## Evidence labels

- MEASURED: все CP/PVQ local/functional numbers выше, artifact roundtrip, lookup/encoding latency/throughput, coverage audit, recovery numbers.
- PROJECTED: complete10GB byte projection через coordinated Phase13 Agent1/PR49 non-PLE ledger; full-table encoding time linear projection.
- NOT_MEASURED: downstream KLD/PPL/generation CP/CPS3 candidates, Windows/RX570 end-to-end speed, semantic full-table artifact quality.
- PROJECTED: full-table encoding time `21–24h` is a linear projection from first4096 rows, not a completed full-table measurement.
- EXTERNAL MEASURED coordination: PVQ17 control catastrophic KLD/PPL in Agent4 PR50 controlled surrogate; это не measurement CP/CPS3 и не integrated packed codec evidence.
- PUBLISHER-only: QTIP/CP paper claims; они использовались как algorithmic motivation, не как local evidence.
