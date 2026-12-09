# Phase 6 — Downstream Loss-Aware Compression and End-to-End Validation: DECISION

## Короткий вердикт

**Experiment 1 выполнен. Local relative L2 сам по себе является ненадёжным scalar predictor model-quality degradation в проверенном controlled harness.**

Ошибки routed mixture output действительно доходят до final logits уже при local relative L2 0.01, но downstream response сильно зависит от слоя, домена и direction и не масштабируется как простая монотонная функция local relative L2. При этом mean ΔNLL/PPL в teacher-forced screen остаются малыми даже там, где token distribution KLD и top-1 flips уже заметны.

**Experiment 2 не запущен по заранее зафиксированному gate:** максимальное direction separation при eps=0.10 составило 1.53x вместо требуемых ≥2x.

**Experiment 3: BLOCKED.** Ветка PR #19 не содержит сериализованных `embed_lowrank16_row` adapter tensors; локальных adapter artifacts нет, дешёвое воспроизведение невозможно без teacher extraction/training artifacts, а correct core projection patching с re-quantization control отсутствует. Подмена end-to-end проверки local error не выполнялась.

## Что именно измерено

Использовался controlled runtime `IQ3_XXS core + exact BF16 PLE`, pinned local llama.cpp research instrumentation. Это **MEASURED controlled isolated intervention**, но **SURROGATE** относительно полной BF16 модели. Это не integrated codec validation и не autoregressive generation test.

Проверялась controlled replacement/perturbation routed mixture output:

- middle layer 10: zero, random, self-direction, coordinate-roll direction при relative norm 0.01/0.05/0.10;
- late layer 39: zero, random, self, roll при relative norm 0.10;
- independent heldout corpus из final-20% test slices, 2940 tokens, 5 full 512-token chunks, 1275 token positions с logits comparison;
- domains: English, Russian, Polish, math, Python, JavaScript, JSON/tool.

Actual compression residual replay не выполнен: Phase 5 residuals не сохранены как position-aligned artifact для этого нового independent test split; использование старых activations было бы неправильной подменой.

## Control validation

Zero-perturbation control прошёл заранее зафиксированные gates:

| metric | measured | gate |
|---|---:|---:|
| mean token KLD | 8.69195e-07 | ≤1e-6 |
| mean ΔNLL | -2.63664e-07 | abs ≤1e-6 |
| top1 agreement | 1.000000 | 1.0 |
| hidden probe rel-L2 at layers 11/20/30 | 0.0 | exact control |

Baseline discrepancy отдельно измерена против uninstrumented controlled runtime: mean KLD **8.69195e-07**, mean abs KLD **6.45445e-06**, p90 KLD **1.30392e-05**, max abs KLD **5.86413e-05**, mean ΔNLL **-2.63664e-07**, top1 agreement **1.0**. Это соответствует noise floor quantized uint16 base-logit storage llama.cpp. Полная BF16 teacher discrepancy не измерена, потому что полный BF16 checkpoint не скачивался.

## Основные aggregate результаты

### Layer 10, local perturbation norm 0.10

| direction | mean KLD | p90 KLD | mean ΔNLL | PPL ratio | top1 agreement |
|---|---:|---:|---:|---:|---:|
| random seed1 | 0.010123 | 0.024705 | -0.001976 | 0.998026 | 0.970196 |
| random seed2 | 0.013101 | 0.026184 | 0.005342 | 1.005356 | 0.965490 |
| coordinate roll | 0.013405 | 0.032323 | 0.005756 | 1.005773 | 0.964706 |
| self direction | 0.015177 | 0.030165 | 0.001967 | 1.001969 | 0.953725 |

### Layer 39, local perturbation norm 0.10

| direction | mean KLD | p90 KLD | mean ΔNLL | PPL ratio | top1 agreement |
|---|---:|---:|---:|---:|---:|
| random | 0.001087 | 0.002710 | 0.000654 | 1.000654 | 0.992941 |
| coordinate roll | 0.001088 | 0.002911 | 0.001127 | 1.001128 | 0.985882 |
| self direction | 0.000711 | 0.001835 | -0.001843 | 0.998158 | 0.992157 |

При одинаковой local norm 0.10 late-layer response в этом teacher-forced screen примерно на порядок меньше middle-layer response. Это нельзя напрямую экстраполировать на autoregressive generation или integrated codec.

## Magnitude response и надёжность local relative L2

Для layer 10 pooled random/self/roll correlations:

- Pearson(local relative L2, mean KLD) = **0.7533**;
- Spearman = **0.8155**.

Однако эти корреляции не означают, что local L2 является надёжным predictor:

1. При eps=0.01 mean KLD уже около **0.009–0.010**.
2. При eps=0.10 mean KLD остаётся около **0.010–0.015**.
3. mean KLD / local relative L2 падает примерно с **0.9–1.0** при eps=0.01 до **0.10–0.15** при eps=0.10.
4. При eps=0.10 direction separation только **1.31x** на layer10 и **1.53x** на layer39, ниже gate 2x, но достаточно, чтобы одинаковый local L2 давал заметно разный downstream effect.
5. Mean ΔNLL иногда отрицателен; KLD и top1 disagreement растут быстрее, чем teacher-forced NLL degradation. Поэтому одна скалярная local error не различает benign distribution jitter и качественно важные errors.

Вывод: **local relative L2 полезен как rough magnitude control, но недостаточен как самостоятельный acceptance metric**. Нужны downstream logits/NLL/KLD measurements или хотя бы sensitivity-weighted residuals.

## Hidden-state propagation для layer 10 eps=0.10

Mean relative L2 полного hyperconnected residual state после downstream layers:

| direction | layer11 mean | layer20 mean | layer30 mean | layer30 max |
|---|---:|---:|---:|---:|
| random | 0.01955 | 0.07216 | 0.10012 | 1.09524 |
| coordinate roll | 0.02006 | 0.07375 | 0.10256 | 1.07302 |
| self | 0.02204 | 0.07805 | 0.10652 | 1.14445 |

Интерпретация: perturbation быстро dilute'ится в большом residual/hyperconnected state, но относительное downstream deviation не исчезает; к layer30 mean возвращается примерно к исходному масштабу 0.10, а tail max превышает 1.0. Это evidence propagation, а не доказательство catastrophic generation failure.

## Domain sensitivity для layer 10 eps=0.10

Mean KLD по доменам различается на порядки:

| domain | random | roll | self |
|---|---:|---:|---:|
| Russian | 0.03346 | 0.04323 | 0.03636 |
| Polish | 0.03208 | 0.02375 | 0.02738 |
| English | 0.01635 | 0.02019 | 0.03029 |
| JavaScript | 0.01417 | 0.01328 | 0.01964 |
| Python | 0.00556 | 0.00609 | 0.00687 |
| math | 0.00441 | 0.00609 | 0.00588 |
| JSON/tool | 0.00094 | 0.00127 | 0.00115 |

Ограничение: Polish имеет только 30 evaluated token positions в текущем 512-token chunk layout, поэтому Polish numbers являются high-variance tail evidence, а не stable domain estimate.

## Experiment 2 — Loss-aware diagnostic candidate

Не выполнен. Заранее зафиксированный gate требовал direction separation ≥2x при одинаковой local magnitude. Measured max/min ratio:

- layer10: **1.307x**;
- layer39: **1.530x**.

Следовательно, evidence недостаточно для output-sensitivity/Jacobian-weighted compression diagnostic. Запуск compression experiment без выполнения gate повторил бы ошибку premature scaling.

## Experiment 3 — PLE Scalar1+rank16 validation

**BLOCKED**, не failed и не passed.

Причины:

1. PR #19 содержит aggregate/local metrics, но не содержит сериализованные `embed_lowrank16_row` adapter tensors.
2. Локальные adapter artifacts отсутствуют.
3. Дешёвое воспроизведение невозможно: teacher extraction inputs/training artifacts не сохранены в текущем окружении.
4. Correct runtime correction/core projection patching с контролем re-quantization error не реализован.
5. Диска недостаточно для безопасной полной temporary copy 40.96GB BF16 PLE плюс 15.54GB core; row-level backup остаётся возможным, но это не решает отсутствие adapters/projection harness.

`PLE_VALIDATION.csv` фиксирует BLOCKED status. Local error из PR19 не подменял end-to-end KLD test.

## GPU/budget/evidence boundaries

Valid final suites заняли:

- layer10: **226.93s wall**, 12 runs including reference;
- layer39: **94.88s wall**, 5 runs including reference;
- valid suite total: **321.81s = 5.36min**;
- peak observed VRAM: **3102MiB** на Tesla T4.

Дополнительное GPU время было потрачено на iterative harness bring-up, smoke controls и baseline discrepancy measurement; консервативно общий initial GPU-related execution остался ниже 15-minute cap, но valid final suite time составляет только 5.36min. Tesla T4 measurements не являются RX570/Polaris evidence.

## GO / NO-GO / INCONCLUSIVE

| вопрос | verdict |
|---|---|
| Надёжен ли local relative L2 как standalone predictor quality degradation? | **NO-GO as standalone predictor** |
| Влияют ли routed mixture errors на downstream hidden/final logits? | **YES, MEASURED isolated intervention** |
| Есть ли достаточное direction separation для loss-aware compression diagnostic? | **NO-GO по predefined gate** |
| Experiment 2 compression diagnostic | **NOT RUN — gate failed** |
| Experiment 3 PLE rank16 validation | **BLOCKED** |
| End-to-end BF16 quality claim | **INCONCLUSIVE / unavailable** |

## Точные команды воспроизведения

```bash
# independent test corpus
python3 experiments/phase6/downstream_aware/build_test_corpus.py

# layer10 full screen
python3 experiments/phase6/downstream_aware/run_downstream.py --layer 10 --chunks 5 --budget-s 660

# layer39 bounded late-layer screen
python3 experiments/phase6/downstream_aware/run_downstream.py --layer 39 --chunks 5 --budget-s 240 --eps010-only

# consolidate
python3 experiments/phase6/downstream_aware/analyze_downstream.py
python3 experiments/phase6/downstream_aware/make_audit.py
```

Runtime patch: `experiments/phase6/downstream_aware/llama_cpp_phase6_research.patch`, base llama.cpp commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`, patch sha256 `6ad019030eb92c4d5cb14b726519efbe79332ae02861d7f816babfa7296d9205`.

## Файлы результатов

- `results/phase6/downstream_aware/DOWNSTREAM_SENSITIVITY.csv`
- `results/phase6/downstream_aware/LOGITS_QUALITY.json`
- `results/phase6/downstream_aware/PLE_VALIDATION.csv`
- `results/phase6/downstream_aware/GPU_ENVIRONMENT.json`
- `results/phase6/downstream_aware/DATA_AUDIT.json`
- `results/phase6/downstream_aware/TEST_CORPUS_MANIFEST.json`
- `results/phase6/downstream_aware/RAW_RUNS.tar.gz` — compressed token-level outputs, perturb/probe stats и run logs; large probe tensors и GGUF не включены
