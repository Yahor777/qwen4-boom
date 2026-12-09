# Phase 4 Agent 1 — PLAN: training-aware MoE distillation

Дата: 2026-12-09. Ветка: `devin/phase4-moe-distillation`.

## 1. Вопрос

Можно ли физически сократить routed experts Qwen4-35B-A3B со 256 до 160/144/140/128 и восстановить заметную часть качества через teacher-student adaptation?

Этот план фиксирует критерии **до** получения результатов. Любой результат однослойного эксперимента является feasibility screen, а не end-to-end validation.

## 2. Ограничения доказательности

Запрещено считать доказательством качества:

- cosine similarity, relative L2 или surrogate error сами по себе;
- synthetic-only data;
- theoretical compression ratio;
- одно aggregate PPL;
- результаты `E128 local-frequency` из Phase 3 из-за validation leakage;
- lossy IQ2/IQ3 teacher как evidence сохранения BF16 quality.

Каждый результат помечается:

- `MEASURED` — реально выполнено на original checkpoint tensors и real text;
- `PROJECTED` — перенос измеренной выборки на больший объём;
- `ANALYTICAL` — byte/math accounting;
- `SURROGATE` — layer-level proxy, не доказывающий end-to-end quality.

## 3. Pre-registered критерии

### 3.1 Минимальный research-positive результат однослойного screen

Screen считается положительным только если одновременно:

1. combined или expert-output distillation уменьшает held-out output MSE минимум на **30%** относительно соответствующего untrained pruned student;
2. улучшение видно минимум в **5 из 7** доменов;
3. worst-domain held-out degradation после обучения не хуже untrained student более чем на **10%**;
4. survivor router mass/selection не collapse в один expert: effective number of selected experts по validation tokens > 8;
5. physical cache ≤2 GiB и нет использования validation/test для обучения или выбора гиперпараметров.

### 3.2 Что нельзя объявлять

- Нельзя объявлять GO для complete model только по layer0.
- Нельзя объявлять сохранение BF16 quality без full teacher end-to-end evaluation.
- Нельзя объявлять 10 GB fit без physical artifact accounting для PLE, non-expert tensors, metadata и runtime format.
- Нельзя объявлять successful retraining только потому, что trained student лучше untrained E128.

### 3.3 Decision ladder

- `GO for expanded layer sweep`: выполнен критерий 3.1 на original weights/real text.
- `INCONCLUSIVE`: pipeline работает, но improvement маленький/нестабильный или ресурсы не позволяют meaningful training.
- `NO-GO for training-aware pruning`: original-weight teacher screen не даёт устойчивого восстановления даже на layer0 либо выявляет fundamental routing/capacity collapse.

## 4. Data protocol

Минимальные домены:

- English;
- Russian;
- Polish;
- Math;
- Python;
- JavaScript;
- Structured JSON / tool calling.

Разделение до обучения:

- calibration: первый фиксированный 64-token chunk/domain;
- validation: следующий фиксированный 64-token chunk/domain;
- test: следующий фиксированный 64-token chunk/domain.

Размер chunk уменьшен до 64 до запуска screen из-за CPU-only linear-attention cost. Это bounded feasibility screen с низкой statistical power, не quality benchmark.

Validation используется только как diagnostic split и не используется для обучения, ранней остановки, выбора checkpoint, подбора параметров или threshold tuning: обучение останавливается на фиксированном pre-registered числе epochs. Test не используется для обучения, early stopping или threshold tuning. Если test не выполняется из-за compute, это явно записывается.

Seed: `20261209`. pinned checkpoint revision: `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.

## 5. Architectures

Teacher/baseline:

- E256 original layer0 teacher.

Students:

1. `e160_pr8` — existing PR8 output-influence selection.
2. `e128_pr8` — existing PR8 output-influence selection.
3. `perlayer_total5760_layer0` — layer0 allocation 140 experts, selected by PR8 output-influence ordering.
4. `perlayer_total6080_layer0` — layer0 allocation 144 experts, selected by PR8 output-influence ordering.

`top_k=8` сохраняется. Local-frequency selection не используется.

## 6. Training experiments

### Experiment A — router distillation

Losses:

- survivor-conditioned router KL: teacher probabilities, renormalized на surviving experts, используется как diagnostic; при row-copy initialization она математически почти нулевая и поэтому не может быть самостоятельным evidence of learning;
- router-only adaptation обучается через output-matching loss, а не через trivial survivor-conditional KL;
- optional router logit MSE на surviving rows;
- routing entropy, load balancing и effective number of experts.

### Experiment B — expert output distillation

Для fixed layer0 MLP inputs:

- student initialized из surviving original expert rows;
- output MSE к exact teacher MoE+shared-expert output;
- варианты: full surviving expert adaptation и/или low-rank residual adapters.

### Experiment C — combined

Комбинация:

- output MSE;
- survivor-conditioned router KL;
- load-balancing penalty;
- optional final logits KL/hidden-state losses только в full-model extension, не в layer0 screen.

## 7. Required measurements

Для каждого candidate/mode:

- per-domain train/validation/test output MSE и relative improvement vs untrained;
- router KL, entropy, top-1 agreement после mapping где определено, survivor mass, load balancing;
- effective number of experts/token;
- cache bytes, downloaded bytes, peak RSS, wall time;
- model/student parameter count and analytical physical bytes;
- exact commands, seeds, dataset hashes, checkpoint revision.

End-to-end PPL/KL/top-p, peak VRAM, loading time, prefill/decode tok/s обязательны для full-model candidates, но недоступны в layer0 screen и не будут fabricated.

## 8. Bounded execution plan

1. Stream only original layer0 non-expert tensors, embedding rows and union of required expert rows through HTTP range reads.
2. Compute exact original-weight teacher layer0 MLP inputs/outputs for real domain text. Weights upcast BF16→FP32; это отмечается как numerical precision caveat.
3. Train bounded CPU-only screen. GPU недоступен на этой машине; full training не начинается.
4. Если teacher/cache/compute невозможны, зафиксировать infrastructure block вместо pseudo-results.

## 9. Reproduction

Основная команда после установки dependencies:

```bash
bash experiments/phase4/moe_distillation/run_layer0_screen.sh
```

Артефактные binary caches не коммитятся. Коммитятся scripts, reference selection metadata, JSON/CSV measurements и reports.
