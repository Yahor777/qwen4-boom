# Phase 4 Agent 1 — DECISION: training-aware MoE distillation

Дата: 2026-12-09. Ветка: `devin/phase4-moe-distillation`.

## 1. Итоговый статус

**INCONCLUSIVE для общей гипотезы training-aware expert distillation; NO-GO для использования текущего bounded lightweight adaptation как доказанного пути к 10 GB.**

Это не является доказательством невозможности full-scale retraining: combined adaptation даёт маленький, но иногда положительный local signal. Однако величина восстановления на порядок ниже pre-registered threshold, поэтому текущий lightweight pipeline не оправдывает расширение эксперимента или quality claims.

Количественно pre-registered positive criterion не выполнен: требовалось ≥30% held-out reduction output MSE минимум в 5/7 доменов; лучший test result combined составил только **+2.16%** для E128, total5760 +1.66%, total6080 +1.55%, а E160 только +0.06%.

## 2. Что именно исследовано

Выполнен bounded CPU-only teacher-student feasibility screen для **layer 0** оригинального checkpoint:

- teacher: `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`;
- веса teacher: оригинальные BF16 checkpoint tensors, полученные HTTP range reads и upcast в FP32 для CPU compute;
- student initialization: surviving original expert/router rows;
- `top_k=8` сохранён;
- домены: English, Russian, Polish, math, Python, JavaScript, structured JSON/tool;
- split: 64 calibration / 64 validation / 64 test tokens per domain;
- validation diagnostic-only; validation не использовался для training, early stopping, checkpoint selection или threshold tuning;
- test не использовался для обучения или выбора гиперпараметров.

Это **SURROGATE layer-level evidence**, не end-to-end quality validation.

## 3. Действительно выполненные эксперименты

1. **Experiment A, router adaptation**: router-only student обучался через output-matching loss. Survivor-conditioned KL использовался как diagnostic, потому что при row-copy initialization он математически почти нулевой и не может быть самостоятельным evidence of learning.
2. **Experiment B, expert output distillation**: surviving experts получили low-rank residual LoRA adapters rank 8 и обучались по exact teacher MoE+shared-expert output MSE.
3. **Experiment C, combined**: router + LoRA expert adaptation с output MSE, survivor-conditioned router KL и load-balancing penalty.
4. **Leakage audit**: exact token-id hash disjointness calibration/validation/test.
5. **Physical byte accounting**: полный text-model budget по исправленным Phase 3 architecture-audit totals плюс separate MTP/vision и unmerged LoRA overhead.

Не выполнено:

- full-model teacher-student training;
- final logits KL;
- downstream hidden-state propagation после layer0;
- multi-layer layer-wise distillation;
- end-to-end PPL/KL/top-p/decode measurements;
- full surviving expert fine-tuning;
- отдельный non-LoRA residual adapter arm.

Причина: на CPU-only машине уже один layer0 screen достиг peak RSS 9.662 GB, а full model требует streaming/cache порядка 105 GiB весов, что несовместимо с cache budget 2 GiB и RAM 32 GB без multi-pass network streaming. GPU не использовался по требованию.

## 4. Основные численные результаты

`Δ` — improvement output MSE относительно соответствующего untrained student; положительное значение лучше.

| architecture | experts | untrained test MSE | combined test Δ | output-only test Δ | router-only test Δ | combined validation Δ | teacher top8 survivor weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| E128 PR8 | 128 | 0.000262456 | **+2.16%** | +0.16% | **−14.26%** | +1.78% | 71.0% |
| E160 PR8 | 160 | 0.000137835 | **+0.06%** | +0.13% | **−34.76%** | +0.29% | 81.7% |
| per-layer total5760 layer0 | 140 | 0.000196769 | **+1.66%** | +0.14% | **−21.90%** | +1.73% | 76.3% |
| per-layer total6080 layer0 | 144 | 0.000173833 | **+1.55%** | +0.15% | **−25.65%** | +1.67% | 78.0% |

Untrained test output error относительно zero-output baseline (`MSE(student)/MSE(teacher output)`): E128 4.20%, E160 2.21%, total5760 3.15%, total6080 2.78%. Это показывает, что local layer0 error уже мал по magnitude; однако Phase 3 end-to-end degradation большой, поэтому layer0 magnitude нельзя использовать как evidence безопасности downstream propagation.

Domain consistency on test:

| architecture | output-only domains improved | combined domains improved | worst-domain combined Δ |
|---|---:|---:|---:|
| E128 PR8 | 7/7 | 6/7 | −3.11% Python |
| E160 PR8 | 7/7 | 3/7 | −8.71% Russian |
| total5760 layer0 | 7/7 | 5/7 | −4.79% Python |
| total6080 layer0 | 7/7 | 3/7 | −5.35% Python |

Интерпретация:

- output-only LoRA даёт статистически крошечный, практически negligible improvement порядка 0.009–0.558% по доменам;
- paired token bootstrap даёт positive intervals для output-only (+0.129–0.165%), а combined положителен для E128 (+2.16%, optimistic 95% CI +0.992…+3.507%), total5760 и total6080, но не для E160 (+0.058%, CI −1.445…+1.621%); intervals являются optimistic, потому что autocorrelation токенов не моделируется;
- combined даёт лишь маленький inconsistent recovery: положительный для E128/140/144, практически нулевой для E160, и всегда на порядок ниже 30% threshold;
- router-only adaptation устойчиво ухудшает output MSE и снижает overlap с teacher top8;
- collapse в один expert не наблюдается: effective experts остаётся примерно 105–135, usage active почти все surviving experts, max usage share 2.3–4.1%; следовательно провал не является trivial load-balancing collapse.

Полные aggregate/per-domain/token-level данные:

- `results/phase4/moe_distillation/layer0_distillation_screen.json`
- `results/phase4/moe_distillation/layer0_aggregate_summary.csv`
- `results/phase4/moe_distillation/layer0_domain_summary.csv`
- `results/phase4/moe_distillation/layer0_distillation_screen_tokenwise.csv`
- `results/phase4/moe_distillation/layer0_bootstrap_test_improvement.csv`

## 5. Routing observations

Untrained test routing:

| architecture | teacher top8 weight on surviving experts | teacher/student top8 overlap | normalized teacher top8 mass captured by student |
|---|---:|---:|---:|
| E128 | 71.0% | 68.8% | 71.0% |
| E160 | 81.7% | 80.0% | 81.7% |
| total5760 layer0 | 76.3% | 74.0% | 76.3% |
| total6080 layer0 | 78.0% | 75.6% | 78.0% |

После combined training overlap немного снижается, а captured mass почти не меняется. Например E160: overlap 80.0%→78.6%, captured 81.7%→80.9%. Router-only снижает overlap сильнее и одновременно ухудшает output MSE. Это опровергает идею, что light router recalibration может заменить missing expert computation.

## 6. Сравнение с Phase 3

Phase 3 end-to-end untrained pruning evidence:

| candidate | Phase 3 mean PPL ratio | max domain ratio | quality status |
|---|---:|---:|---|
| E160 PR8 | 1.300 | 1.941 | MEASURED end-to-end degradation |
| E128 PR8 | 1.840 | 3.178 | MEASURED end-to-end degradation |
| E128 local-frequency | invalid | invalid | leakage in calibration/validation |

Layer0 MSE screen не сравним численно с end-to-end PPL ratio. Поэтому нельзя утверждать, например, что +2.16% layer0 improvement уменьшит PPL ratio 1.840 до какого-либо конкретного значения. Корректное сравнение качественное:

- Phase 3 показал большое untrained end-to-end degradation;
- Phase 4 показал, что bounded teacher-student adaptation почти не уменьшает даже локальный layer0 error;
- следовательно, нет основания ожидать восстановления end-to-end PPL без качественно другого масштаба/метода обучения.

## 7. Physical byte accounting

Эти строки являются **ANALYTICAL + PROJECTED** по Phase 3 mixed-precision packing, не measured trained artifact. Они используют corrected reserve32MB architecture-audit totals.

| architecture | complete text total excl. MTP/vision, bytes | margin to 10 GB | margin after MTP | total incl. MTP+vision | unmerged 40-layer LoRA BF16 overhead |
|---|---:|---:|---:|---:|---:|
| E128 | 9,967,893,457 | +32,106,543 | −454,685,649 | 11,347,828,145 | 209,715,200 |
| E160 | 9,967,968,936 | +32,031,064 | −454,761,128 | 11,347,903,624 | 262,144,000 |
| total5760 | 9,967,909,344 | +32,090,656 | −454,701,536 | 11,347,844,032 | 235,929,600 |
| total6080 | 9,967,855,492 | +32,144,508 | −454,647,684 | 11,347,790,180 | 249,036,800 |

Выводы:

1. Даже optimistic text-only budget оставляет только ~32 MB decimal margin.
2. Если target standalone включает MTP, все варианты превышают 10 GB на ~455 MB.
3. Если включает MTP+vision, total около 11.348 GB.
4. Если LoRA adapters не merge в `down_proj` перед quantization, rank-8 BF16 adapters сами по себе уничтожают 10 GB budget.
5. Merge возможен математически, но влияние merged delta на quantization error не измерено.

## 8. Leakage/resource audit

- Leakage audit: **PASS**, exact chunk collisions: none.
- Local-frequency selection не использовался.
- PR8 output-influence selections использовались как read-only Phase 3 reference.
- Local cache: **1,689,654,709 bytes**, ниже 2 GiB budget `2,147,483,648`.
- Full checkpoint не скачивался; использовались safetensors headers и HTTP range reads.
- Peak RSS screen: **9,662,005,248 bytes**.
- Peak VRAM: **0**, GPU не использовался.
- Wall time cold-cache run: около **89 s**.
- Teacher activated union: **249/256 layer0 experts** across calibration/validation/test. Это важный negative scalability signal: даже 448 calibration + 448 validation + 448 test tokens активируют почти все experts на layer0.

Raw dataset hashes, chunk hashes, exact command, seed и teacher artifact hash сохранены в JSON.

## 9. Какие гипотезы опровергнуты или ослаблены

1. **Router-only light adaptation может восстановить missing expert routing** — опровергнуто в bounded layer0 screen: test MSE ухудшился на 14.3–34.8%.
2. **LoRA output matching quickly restores pruned capacity** — не подтверждено: improvement ≤0.16% aggregate, далеко ниже 30% threshold.
3. **Combined router+expert loss даёт additive benefit** — не подтверждено: E128 +2.16%, total5760 +1.66%, total6080 +1.55%, но E160 только +0.06%; все далеко ниже 30% threshold.
4. **Collapse/load imbalance является главным объяснением failure** — не подтверждено: routing остаётся diffuse и balanced.
5. **Small layer0 screen можно использовать как evidence end-to-end quality** — прямо отвергнуто методологически; это только surrogate feasibility screen.

## 10. Что заслуживает продолжения

Не рекомендуется расширять текущий lightweight post-hoc adaptation pipeline без изменения постановки.

Если направление всё же продолжается, следующий minimal informative experiment:

1. выбрать 2–3 representative layers, включая late layer;
2. использовать full surviving expert fine-tuning, не только rank-8 LoRA;
3. обучать на значительно большем calibration corpus;
4. включить downstream hidden-state reconstruction loss и final logits KL для truncated teacher/student subgraph;
5. заранее fixed hyperparameters, validation только diagnostic;
6. выполнить end-to-end PPL/KL/top-p evaluation хотя бы на reduced context.

Однако это уже full-scale training research и требует либо GPU slot, либо существенно большего cache/RAM/network budget. Текущий GPU constraint не позволяет выполнить такой experiment в этой ветке.

## 11. Ответ на главный вопрос

**Можем ли мы научить 128–160 экспертов выполнять функции 256 экспертов, сохраняя исходные возможности модели?**

На основании выполненного original-weight layer0 screen: **нет доказательств, что можем**. Более того, bounded post-hoc adaptation почти не восстанавливает локальный teacher output: лучший test improvement только +2.16%, а для E160 combined результат практически нулевой. Поэтому structural pruning + lightweight distillation **не должен считаться viable path к quality-preserving 10 GB Qwen4**.

Полное масштабное retraining остаётся научно **INCONCLUSIVE**, но текущий результат не оправдывает запуск дорогого full-model training без новой сильной гипотезы и без выделенного compute budget.

## 12. Воспроизведение

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 -m pip install --user -r experiments/phase4/moe_distillation/requirements-phase4.txt
python3 -m pytest experiments/phase4/moe_distillation/test_moe_distill.py -q
bash experiments/phase4/moe_distillation/run_layer0_screen.sh
python3 experiments/phase4/moe_distillation/summarize_layer0_results.py
python3 experiments/phase4/moe_distillation/physical_budget.py
python3 experiments/phase4/moe_distillation/bootstrap_tokenwise.py
```

Seed: `20261209`. Main branch не изменялся. GPU не использовался.
