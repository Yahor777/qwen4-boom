# Phase 4 expert_qat DECISION

Дата: 2026-12-09. Ветка: `devin/phase4-expert-qat`. Измерительный commit: `b5e27c9cd576913ad6045f25c6a0e8492238d74d`; review fixes: `e27a0eb6db6805eb710f13165c73f7c4f0317f7f` и `c3afde47e7063cc5ebd496ca741b704ac969c3da`.

## Краткий verdict

**Можем ли мы сохранить 256 экспертов, но обучить их работать в существенно более компактном формате весов?**

**Технически QAT помогает локально для Q2/Q3, но для цели complete standalone модели <=10,000,000,000 bytes текущий ответ — NO-GO для исследованных Q2/Q3/Q4 E256 форматов и INCONCLUSIVE для качества низкобитового QAT.**

Количественно:

1. **Storage NO-GO для implemented Q2-Q4 E256:** самый компактный реализованный формат, nonuniform Q2/group256, занимает **8.30734336 GB decimal** только для expert weights. Strict Phase 3 expert budget — **4.508783104 GB**, то есть требуется не более **1.119768 bits/parameter**, а реализованный минимум — **2.063151 bits/parameter**.
2. **Complete-model storage NO-GO для expert-QAT alone:** даже если PLE условно считать бесплатным, а остальные non-expert tensors оставить BF16, на все experts остаётся только **1,738,903,048 bytes**. Даже идеальный 1-bit payload без scales/metadata занимает **4,026,531,840 bytes**. Это **ANALYTICAL** hard accounting, не quality claim.
3. **Quality INCONCLUSIVE:** BF16 end-to-end teacher недоступен в данном environment. Поэтому нет допустимого end-to-end logits KL/NLL/PPL/top-agreement evidence и невозможен GO по заранее зафиксированному gate из `PLAN.md`.
4. **Bounded SURROGATE encouraging result:** QAT уменьшил validation squared output error относительно PTQ при одинаковых serialized bytes на **76.63%** для nonuniform Q2/group128 и на **29.34%** для nonuniform Q3/group128. Но это только local SwiGLU output на synthetic diagonal-Gaussian activations, не доказательство качества модели.
5. **QAT не является универсальным улучшением:** для Q4/group128 validation error ухудшился на **26.17%** для affine и на **37.68%** для nonuniform. Поэтому гипотеза «обучение под формат всегда помогает» опровергнута в этом bounded screen.

Итоговая формулировка verdict:

- **GO:** нет.
- **NO-GO:** для утверждения, что implemented Q2/Q3/Q4 expert QAT при E256 достаточен для complete модели <=10 GB decimal.
- **INCONCLUSIVE:** для вопроса, может ли hypothetical <=1-bit/ternary/custom-codebook QAT сохранить качество при агрессивном сжатии остальных компонентов. Это не исследовано end-to-end и не может быть подтверждено текущими данными.

## 1. Что именно исследовано

Primary scope сохранял **E256 и top-k=8**. Pruning не применялся. Проверялись expert weights `gate_up_proj` и `down_proj` оригинального `Qwen/Qwen4-35B-A3B`, pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.

Исследованы:

- affine Q2/Q3/Q4 с group sizes 64/128/256;
- nonuniform Q2/Q3/Q4 Lloyd-style codebooks с group sizes 64/128/256;
- custom physical packing formats `QATAFF1` и `QATNUQ1`;
- fake-quantization training со straight-through/local-piecewise surrogate gradients;
- activation-moment-matched local expert output matching;
- precision allocation по Phase 3 output-influence/layer-relative importance;
- physical GGUF/storage feasibility;
- CPU decode cost naive research kernel.

Не исследовано end-to-end: router logits, hidden-state propagation through all 40 layers, full-model logits, NLL/PPL/KL, long context, domain quality и production GGUF runtime.

## 2. Какие эксперименты действительно выполнены

### Experiment 0: resources/teacher/data audit — выполнен

MEASURED environment:

- CPU threads: 8;
- RAM: 33,655,410,688 bytes;
- GPU: отсутствует, `torch_cuda_available=false`;
- PyTorch: `2.14.1+cpu`;
- disk free на момент audit: 58,973,077,504 bytes;
- cache including public imatrix: **414,702,096 bytes**, ниже 2 GiB budget;
- full checkpoint не скачивался.

Использованные representative experts:

| layer | expert | selection |
|---:|---:|---|
| 0 | 179 | max aggregate count |
| 10 | 215 | max aggregate count |
| 20 | 94 | max aggregate count |
| 39 | 11 | max aggregate count |

BF16 teacher end-to-end недоступен: полный checkpoint около 105.842 GiB, RAM около 31 GiB, GPU нет, cache budget 2 GiB. IQ3 runtime не использовался как teacher evidence. Это **ANALYTICAL** feasibility conclusion по teacher availability.

### Experiment A: uniform local QAT screen — выполнен

Для каждого из 4 experts выполнены:

- 18 PTQ configurations: 2 kinds × 3 bit widths × 3 group sizes;
- 8 QAT configurations;
- всего 72 PTQ rows и 32 QAT rows;
- seed `20261209`;
- 96 steps, batch 64, 6,144 fresh independent synthetic training rows per expert;
- 96 calibration-eval rows и 96 validation rows per expert;
- physical packing roundtrip для всех configurations.

Важное методическое раскрытие: ранний smoke run использовал повторно маленький calibration set и показал ожидаемый finite-sample overfitting. Для финального run hyperparameters не менялись, но training rows стали fresh independent samples из той же synthetic distribution. Это исправление методики, а не tuning по validation; тем не менее результат следует считать bounded feasibility screen, а не confirmatory benchmark.

### Experiment B/C: allocation и recovery prototype — выполнен в bounded form

- Реализован greedy/exhaustive allocation script.
- Использован Phase 3 `EXPERT_IMPORTANCE.csv` как read-only input, exact sha256 `47ba37546ee62972f5797a44859d226d8f249521e43d94a39f92a5b0787641db`.
- Precision assignment не использовал validation.
- Calibration-aware allocation использовал только calibration-eval error.
- Validation применялась только для reporting.
- Полный all-layer/all-expert joint training не запускался.

### Experiment D: storage/GGUF/decode feasibility — выполнен в prototype form

- Custom packed formats сериализуются и bit-exactly восстанавливаются.
- Они **не являются native GGUF plug-compatible types**.
- Native GGUF имеет nearby families `Q4_1/Q5_1`, `Q2_K/Q3_K/Q4_K`, `IQ2/IQ3/IQ4`, но не эти exact group64/128/256 layouts.
- Production llama.cpp kernel не реализован.
- Наивный scalar C kernel измерен локально; это не target-hardware benchmark.

## 3. Полные численные результаты

Полные row-level данные находятся в:

- `results/phase4/expert_qat/LOCAL_PTQ_SCREEN.csv`
- `results/phase4/expert_qat/LOCAL_QAT_SCREEN.csv`
- `results/phase4/expert_qat/SUMMARY.json`
- `results/phase4/expert_qat/storage_allocation_analysis.json`
- `results/phase4/expert_qat/mixed_allocation_screen.json`
- `results/phase4/expert_qat/decode_benchmarks.json`
- `results/phase4/expert_qat/GGUF_SIZE_ACCOUNTING.csv`

### 3.1 Physical storage, exact byte accounting

BF16 reference для двух matrices одного expert: **6,291,456 bytes**. Учтены 64-byte header, fp16 scales/mins/levels, bitpacked indices и 64-byte padding. GB ниже — decimal GB.

| format | bytes/expert | effective bits/param | compression vs BF16 expert | PROJECTED E256 total | PROJECTED E160 total |
|---|---:|---:|---:|---:|---:|
| affine Q2 g64 | 983,168 | 2.5003 | 6.400x | 10.068 GB | 6.292 GB |
| affine Q2 g128 | 884,864 | 2.2503 | 7.110x | 9.061 GB | 5.663 GB |
| affine Q2 g256 | 835,712 | 2.1253 | 7.529x | 8.558 GB | 5.349 GB |
| nonuniform Q2 g64 | 884,992 | 2.2507 | 7.109x | 9.062 GB | 5.664 GB |
| nonuniform Q2 g128 | 835,840 | 2.1257 | 7.527x | 8.559 GB | 5.349 GB |
| nonuniform Q2 g256 | 811,264 | 2.0632 | 7.756x | **8.307 GB** | **5.192 GB** |
| nonuniform Q3 g128 | 1,229,056 | 3.1257 | 5.119x | 12.586 GB | 7.866 GB |
| affine Q3 g128 | 1,278,080 | 3.2503 | 4.923x | 13.088 GB | 8.180 GB |
| nonuniform Q4 g128 | 1,622,272 | 4.1257 | 3.878x | 16.612 GB | 10.383 GB |
| affine Q4 g128 | 1,671,296 | 4.2503 | 3.764x | 17.114 GB | 10.696 GB |

Выводы из таблицы:

- Uniform Q3/Q4 E256 не помещаются даже в expert-only 10 GB reference.
- Uniform Q2 E256 помещается в expert-only 10 GB, но не в complete model и не в strict Phase 3 expert budget.
- Отдельно обозначенный E160 projection тоже не решает strict budget для implemented Q2: minimum **5.192 GB** против **4.509 GB** budget. E160 не обучался и не валидировался; это только **PROJECTED** storage.

Allocation table accounting также включён отдельно: compact runtime table использует 64-byte header и 8 bytes на expert (`layer`, `expert`, `kind`, `bits`, `group`), то есть **81,984 bytes** для 10,240 experts. В expert-only 10 GB reference allocation weights занимают **9,999,769,984 bytes**, а вместе с table — **9,999,851,968 bytes**. Этот scenario fits только как expert-only reference и не является complete-model feasibility.

### 3.2 Complete-model hard accounting

**ANALYTICAL** exact arithmetic:

| component | bytes |
|---|---:|
| original BF16 checkpoint payload | 113,646,523,896 |
| BF16 expert weights | 64,424,509,440 |
| non-expert including PLE BF16 | 49,222,014,456 |
| BF16 PLE logical payload | 40,960,917,504 |
| other non-expert BF16 | 8,261,096,952 |
| target | 10,000,000,000 |
| expert bytes left if PLE were free and other non-expert stayed BF16 | **1,738,903,048** |
| theoretical 1-bit E256 payload without any metadata | **4,026,531,840** |

Следствие: expert QAT alone не может создать complete <=10 GB artifact. Даже zero-cost PLE и impossible metadata-free 1-bit payload не помещаются в conservative BF16 non-expert accounting. Если non-expert тоже агрессивно сжимать, strict Phase 3 expert budget становится 4.508783104 GB, но implemented Q2-Q4 всё равно не помещаются.

### 3.3 PTQ local output error, validation

Это **SURROGATE**: input vectors synthesized from aggregate imatrix first/second moments; они не являются real per-token activations. Metric — normalized squared output error и its square root (relative RMS) для isolated expert SwiGLU output.

Group128 comparison:

| kind/bits | validation squared error mean | validation relative RMS mean | bytes/expert |
|---|---:|---:|---:|
| affine Q2 | 1.167114 | 1.077236 | 884,864 |
| affine Q3 | 0.166370 | 0.407234 | 1,278,080 |
| affine Q4 | 0.034901 | 0.186537 | 1,671,296 |
| nonuniform Q2 | 1.366084 | 1.160201 | 835,840 |
| nonuniform Q3 | 0.154127 | 0.391908 | 1,229,056 |
| nonuniform Q4 | 0.030892 | 0.175473 | 1,622,272 |

Q2 PTQ catastrophic на этом nonlinear local surrogate: error order 1.0, то есть output error сравним с энергией teacher output. Q3 намного лучше, Q4 ещё лучше.

### 3.4 QAT vs PTQ при одинаковых physical bytes

Все roundtrips exact. Mean across 4 experts. **SURROGATE**, не end-to-end.

| QAT format | PTQ validation sq.err | QAT validation sq.err | PTQ RMS | QAT RMS | validation sq.err reduction | experts improved |
|---|---:|---:|---:|---:|---:|---:|
| affine Q2 g128 | 1.167114 | 0.402835 | 1.080331 | 0.634693 | **+64.66%** | 4/4 |
| affine Q3 g64 | 0.128768 | 0.110595 | 0.358843 | 0.332559 | +12.77% | 3/4 |
| affine Q3 g128 | 0.166370 | 0.125273 | 0.407885 | 0.353940 | **+23.51%** | 4/4 |
| affine Q3 g256 | 0.212993 | 0.139892 | 0.461512 | 0.374021 | **+32.88%** | 4/4 |
| affine Q4 g128 | 0.034901 | 0.043435 | 0.186818 | 0.208409 | **-26.17%** | 0/4 |
| nonuniform Q2 g128 | 1.366084 | 0.299560 | 1.168796 | 0.547321 | **+76.63%** | 4/4 |
| nonuniform Q3 g128 | 0.154127 | 0.106950 | 0.392590 | 0.327033 | **+29.34%** | 4/4 |
| nonuniform Q4 g128 | 0.030892 | 0.041626 | 0.175760 | 0.204024 | **-37.68%** | 1/4 |

Bounded gate `>=20% validation squared-error reduction` выполнен для:

- affine Q2/g128;
- affine Q3/g128;
- affine Q3/g256;
- nonuniform Q2/g128;
- nonuniform Q3/g128.

Но absolute quality остаётся проблемой: QAT Q2 RMS около **0.55-0.63**, намного хуже QAT Q3 около **0.33-0.37**. QAT не показал, что Q2 становится replacement for Q3 даже на этом surrogate.

### 3.5 Per-expert spread для ключевых QAT configurations

| layer/expert | format | PTQ val sq.err | QAT val sq.err | reduction |
|---|---|---:|---:|---:|
| 0/179 | nonuniform Q2 | 1.5904 | 0.3060 | +80.8% |
| 10/215 | nonuniform Q2 | 0.9967 | 0.2859 | +71.3% |
| 20/94 | nonuniform Q2 | 1.0942 | 0.3274 | +70.1% |
| 39/11 | nonuniform Q2 | 1.7830 | 0.2789 | +84.4% |
| 0/179 | nonuniform Q3 | 0.1677 | 0.1127 | +32.8% |
| 10/215 | nonuniform Q3 | 0.1341 | 0.1043 | +22.2% |
| 20/94 | nonuniform Q3 | 0.1385 | 0.1165 | +15.9% |
| 39/11 | nonuniform Q3 | 0.1762 | 0.0943 | +46.5% |
| 0/179 | affine Q4 | 0.0389 | 0.0452 | -16.3% |
| 10/215 | affine Q4 | 0.0301 | 0.0402 | -33.4% |
| 20/94 | affine Q4 | 0.0322 | 0.0498 | -54.6% |
| 39/11 | affine Q4 | 0.0384 | 0.0385 | -0.4% |

### 3.6 Mixed precision allocation toy screen

Это **SURROGATE** over only 4 max-count experts, один на layer. Это не полный router/layer allocation и не end-to-end quality.

Budget — uniform affine Q3/g128 для 4 sampled experts: **5,112,320 bytes**.

Global output-influence weighting, QAT rows:

| allocation | weighted validation sq.err | unweighted validation sq.err | bytes |
|---|---:|---:|---:|
| uniform Q2 | 0.279304 | 0.299560 | 3,343,360 |
| uniform Q3 | 0.107827 | 0.125273 | 5,112,320 |
| uniform Q4 | 0.038619 | 0.043435 | 6,685,184 |
| calibrated mixed Q2/Q3/Q4 | 0.039219 | 0.170045 | 5,014,272 |
| sensitivity mixed Q2/Q3/Q4 | 0.039219 | 0.170045 | 5,014,272 |

Назначение mixed: layer0 и layer10 получили nonuniform Q2, layer20 и layer39 получили affine Q4.

Критическое ограничение: это apparent improvement исчезает при layer-relative weighting. В данном sample один expert на layer, поэтому layer-relative weights равны, и optimal allocation остаётся uniform Q3:

| layer-relative allocation | weighted=unweighted validation sq.err | bytes |
|---|---:|---:|
| uniform Q2 | 0.299560 | 3,343,360 |
| uniform Q3 | **0.125273** | 5,112,320 |
| uniform Q4 | **0.043435** | 6,685,184 |
| mixed Q2/Q3/Q4 calibrated/sensitivity | **0.125273** | 5,112,320 |

Следствие: mixed precision выглядит promising только если cross-layer output-influence weighting действительно отражает routed model impact. Это не доказано. Layer-relative comparison не показывает преимущества mixed allocation на данном sample.

### 3.7 Decode cost prototype

**MEASURED** naive scalar C kernel на этой VM. Top-8 rates ниже — **ANALYTICAL** multiplication by 8, без attention/router/KV/cache/threading. Это не production GGUF kernel и не target RX570/2-core measurement.

| format | one-expert packed matvec ms | analytical top8 expert-only tok/s | packed overhead vs dense gate/up | packed overhead vs dense down |
|---|---:|---:|---:|---:|
| Q2 g128 | 3.359783 | 37.204784 | 2.102479x | 2.414564x |
| Q3 g128 | 3.845090 | 32.508992 | 2.603885x | 2.419190x |
| Q4 g128 | 3.458938 | 36.138260 | 2.051735x | 2.426659x |

Naive Python packed decode overhead был около 943x на одном sample, но это non-representative prototype artifact и не используется для runtime conclusion. C kernel показывает, что scalar bit unpack стоит примерно 2.1-2.6x dense fp32 matvec time на этой VM, но memory bandwidth saving не учтён корректно. Нельзя делать вывод о достижении или недостижении 100 tok/s на target hardware.

### 3.8 Runtime/resource metrics

| metric | result | evidence |
|---|---:|---|
| peak RSS bounded screen | 1,499,897,856 bytes | MEASURED |
| peak VRAM | 0, GPU unavailable/not used | MEASURED |
| checkpoint cache including imatrix | 414,702,096 bytes | MEASURED |
| full-model loading time | unavailable | ANALYTICAL |
| end-to-end prefill tok/s | unavailable | ANALYTICAL |
| end-to-end decode tok/s | unavailable | ANALYTICAL |
| random-access latency full artifact | unavailable; no production GGUF artifact | ANALYTICAL |
| end-to-end NLL/PPL/KL/top agreement | unavailable; no BF16 teacher runtime | ANALYTICAL |

## 4. Leakage audit

MEASURED split audit:

- training rows per expert: 6,144 fresh synthetic rows;
- calibration-eval rows: 96;
- validation rows: 96;
- exact calibration/validation row overlap: **0**;
- exact training/validation row overlap: **0**;
- validation used for training: **false**;
- validation used for allocation selection: **false**;
- validation used for quality thresholds: **false**.

Ограничение: все splits являются iid samples из одного diagonal Gaussian surrogate, построенного по aggregate imatrix moments. Это не independent real activation validation и не domain split. Поэтому leakage отсутствует в narrow row-overlap sense, но evidence остаётся слабым **SURROGATE**.

## 5. Сравнение с Phase 3

Phase 3 surrogate mean relative RMS был:

| method | Phase 3 mean relative RMS |
|---|---:|
| ternary | 0.446 |
| Q2 nonuniform | 0.348 |
| Q3 affine | 0.223 |
| Q4 affine | 0.104 |

Эти числа нельзя напрямую сравнивать как identical metric: Phase 4 использует normalized squared output error isolated SwiGLU на synthetic moment-matched inputs, а Phase 3 использовал другой surrogate. Тем не менее качественное сравнение:

1. Phase 3 warning про ternary остаётся justified; ternary не использовался как winner.
2. В Phase 4 Q2 PTQ catastrophic, а QAT существенно снижает error, но QAT Q2 RMS **0.547** всё ещё хуже QAT Q3 RMS **0.327** и Q3 PTQ RMS **0.392**.
3. Phase 3 strict expert budget incompatibility подтверждена stronger exact packing: implemented Q2 E256 minimum **8.307 GB**, не **<4.509 GB**.
4. Phase 3 mixed-precision direction не подтверждена: apparent benefit зависит от global cross-layer influence weighting и исчезает при layer-relative normalization на 4-expert screen.
5. Phase 3 PLE storage results делают complete-model problem ещё жёстче; expert QAT не может компенсировать non-expert/PLE payload.

## 6. Какие гипотезы опровергнуты

1. **«QAT всегда улучшает quantized model»** — опровергнуто: Q4 ухудшился на 26-38% validation squared error.
2. **«Q2 после QAT становится близким replacement for Q3»** — опровергнуто на local surrogate: QAT Q2 RMS 0.547 vs QAT Q3 RMS 0.327.
3. **«Uniform Q3/Q4 E256 может поместиться в 10 GB experts»** — опровергнуто exact packing: Q3 minimum 12.334 GB, Q4 minimum 16.360 GB.
4. **«Implemented Q2 E256 решает strict complete budget»** — опровергнуто: minimum 8.307 GB против 4.509 GB strict expert budget.
5. **«Theoretical bits/param достаточно»** — опровергнуто: fp16 scales/mins/levels, headers и padding дают например 2.1257 effective bits для nominal Q2/g128.
6. **«Mixed precision automatically superior»** — не подтверждена: benefit зависит от weighting; layer-relative allocation не улучшает uniform Q3 в toy sample.
7. **«Custom packing равен GGUF compatibility»** — опровергнуто: форматы physically serializable, но не native plug-compatible GGUF.

## 7. Какие методы заслуживают продолжения

При наличии качественного BF16 teacher и реальных per-token activations:

1. Nonuniform Q2/Q3 QAT как candidate directions, потому что bounded gate пройден.
2. Joint layer-wise training with router probabilities/top-k routing, а не isolated expert output only.
3. Калибровка на real activation traces с domain labels и heldout domains.
4. Binary/1-bit или sub-2-bit codebooks только как high-risk direction: strict budget требует <=1.119768 average bits/param, а Q2-Q4 не подходят по storage.
5. Conversion into native GGUF K/IQ types или implementation of a real custom GGUF type plus optimized kernel.
6. Sensitivity allocation на all 256 experts per layer with layer-relative normalization and output-influence validation, а не frequency-only.
7. Complete-model co-design: experts cannot be solved independently from PLE, embeddings, attention, shared expert, MTP and runtime metadata.

## 8. Точные команды воспроизведения

Все команды выполнялись из root repository на ветке `devin/phase4-expert-qat`.

```bash
PYTHONPATH=src:. pytest -q tests
python3 experiments/phase4/expert_qat/audit_resources.py
PYTHONPATH=src:experiments/phase4/expert_qat \
  python3 experiments/phase4/expert_qat/run_local_qat_screen.py \
  --layers 0,10,20,39 --samples 192 --steps 96 --batch 64 \
  --out results/phase4/expert_qat
python3 experiments/phase4/expert_qat/run_decode_benchmarks.py
python3 experiments/phase4/expert_qat/allocation_analysis.py \
  --importance-csv results/phase4/expert_qat/phase3_EXPERT_IMPORTANCE.reference.csv
python3 experiments/phase4/expert_qat/mixed_allocation_screen.py
python3 experiments/phase4/expert_qat/summarize_results.py
```

Проверка tests на measurement commit: **22 passed**.

Fixed parameters:

- seed: `20261209`;
- pinned revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`;
- imatrix sha256: `47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694`;
- Phase 3 importance CSV sha256: `47ba37546ee62972f5797a44859d226d8f249521e43d94a39f92a5b0787641db`;
- AdamW: weights lr `3e-4`, quantization params lr `1e-2`, weight decay weights `1e-6`;
- steps `96`, batch `64`, fresh training rows `6144` per expert.

## 9. Точные ограничения метода

1. Нет BF16 end-to-end teacher logits; no NLL/PPL/KL/top agreement.
2. Inputs synthetic diagonal Gaussian, не real hidden activations; нет correlations, router probabilities, token dependencies или domain labels.
3. Только 4 max-count experts, по одному на layers 0/10/20/39; нет median/cold experts в final screen.
4. Нет полной layer-wise или all-expert joint optimization.
5. Нет production GGUF serialization type/kernel.
6. Decode benchmark является naive scalar local prototype, не target hardware.
7. Mixed allocation sample слишком мал и чувствителен к cross-layer weighting.
8. QAT objective — normalized squared expert output error, не logits KL/hidden-state matching across full model.
9. E160 приведён только как storage projection, не как validated experiment.
10. Результаты нельзя использовать как доказательство сохранения качества оригинальной BF16 модели.

## 10. Final decision

**GO/NO-GO/INCONCLUSIVE: NO-GO для implemented Q2/Q3/Q4 E256 expert-QAT route к complete <=10 GB; INCONCLUSIVE для качества hypothetical <=1-bit или более aggressive custom-codebook QAT.**

Практический вывод: QAT действительно может обучать expert weights лучше работать в compact формате на local surrogate, особенно Q2/Q3. Но в рамках исследованных форматов это не решает главную задачу: физический размер E256 слишком велик, end-to-end качество не доказано, а Q2 даже после QAT остаётся существенно хуже Q3 на surrogate output error.
