# Phase 3 CPU3 — expert pruning + mixed precision decision

## Короткий ответ

**Номинально лучшая strict-≤10 GB конфигурация по activation-weighted first-order surrogate — C: pruning + индивидуальная mixed precision.** При global-energy objective это:

- **128 experts/layer**, top-8 routing сохранён;
- logical expert storage **4.508720 GB**, nominal total с non-expert excl. MTP и VQ4D PLE **9.999937 GB**;
- allocation по всем 40 layers: **3003 ternary, 1032 q2-nonuniform, 473 q3, 612 q4** expert matrices из 5120 retained experts;
- mean effective precision retained experts **2.2395 bits/param**;
- surrogate squared error **0.15953**, RMS **0.39941**.

Это **не validated качество полной модели**. При layer-relative objective лучший candidate меняется на **160 experts/layer**; разница между E160 и E128 в global objective мала (**0.16375 против 0.15953**), а worst-layer surrogate у E160 лучше. Поэтому корректный вывод: **E128 — nominal winner одной scalar objective; E160 — более conservative validation candidate. Доказанного “максимального качества” нет до per-token rerouting и end-to-end measurements.**

Production verdict: **NO-GO как validated compression result / INCONCLUSIVE как research screen**.

## Источники данных и статус evidence

### Реально использовано

- Public Unsloth aggregate imatrix: SHA256 `47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694`.
- Calibration extent: **380,928 positions**, modal **3,047,424 routed slots/layer** = positions × top8.
- Exact BF16 expert tensors streamed selectively из `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`; полный checkpoint не материализовался.
- 10,240 expert records: 40 layers × 256 experts.
- Router, attention, shared experts, GDN и другие non-routed-critical компоненты не квантовались и не pruning-овались.

### Ограничения evidence

- Imatrix aggregate содержит counts и `in_sum/in_sum2`, но **не содержит per-token rows, router probabilities или domain labels**.
- Поэтому router probability и доменная специализация в `EXPERT_IMPORTANCE.csv` явно помечены unavailable, а не выдуманы.
- Ошибка удаления — zero-replacement/no-compensation proxy. Точный rerouting после удаления невозможно восстановить из aggregate counts: неизвестно, какой survivor получил бы mass конкретного removed expert на каждом token.
- Quantization error — diagonal activation second-moment first-order surrogate. Нет covariance, nonlinear SwiGLU propagation, inter-layer error propagation или end-to-end loss.
- `iq2like_nonuniform_g128` — не bit-exact llama.cpp IQ2. Это transparent research surrogate: Gaussian Lloyd-Max 4 levels + fp16 scale per group128. Q3/Q4 — affine group128 с fp16 scale+min. Ternary cost использует logical bit-packed `log2(3)+scale` bits, а не обязательно существующий runtime layout.
- Storage numbers — logical payload estimates без GGUF/container/runtime overhead.
- Full-model post-pruning check **не выполнен**: нет per-token traces, masked-router runtime и полной модели в CPU-only бюджете. Это блокer, а не measurement.

## Part 1 — importance findings

Важность не сводится к частоте:

| diagnostic | result |
|---|---:|
| mean log(count)↔log(output influence) correlation | **0.8463** |
| minimum layer correlation | **0.6260** |
| overlap top-160 by count and by output influence | mean **139.975/160**, min **119/160** |
| per-use influence p90/p10 ratio | mean **4.2286** |
| experts with zero activations | **0** |
| input-channel entropy | mean **0.9710**, range **0.8552–0.9919** |

Интерпретация:

1. Частота и output influence коррелируют, но недостаточно сильно для frequency-only pruning. До **41/160** top experts в отдельных layers различаются между count-ranking и influence-ranking.
2. Нет совсем неиспользуемых experts на этой calibration mixture; naive “remove zeros” ничего не даёт.
3. Per-use output influence отличается в разы, поэтому редкий expert не обязательно неважен.
4. Высокая input-channel entropy не доказывает отсутствие domain specialization: это entropy каналов aggregate activations, не domain label measurement.

Полный per-expert результат: `EXPERT_IMPORTANCE.csv`.

## Part 2 — pruning screen, top-8 сохранён

Aggregate activation/influence coverage при removal lowest-importance experts:

| experts/layer | mean retained count coverage | mean removed influence share | max layer removed influence | uniform-Q3 surrogate RMS | nominal total с VQ4D PLE |
|---:|---:|---:|---:|---:|---:|
| 256 | 1.0000 | 0.0000 | 0.0000 | 0.2279 | 18.577 GB |
| 224 | 0.9669 | 0.0158 | 0.0301 | 0.2488 | 16.942 GB |
| 192 | 0.9063 | 0.0496 | 0.0860 | 0.2875 | 15.306 GB |
| 160 | 0.8215 | 0.1032 | 0.1631 | 0.3422 | 13.670 GB |
| 128 | 0.7185 | 0.1799 | 0.2589 | 0.4121 | 12.034 GB |
| 96 | 0.5952 | 0.2848 | 0.3798 | 0.4978 | 10.399 GB |
| 64 | 0.4489 | 0.4264 | 0.5288 | 0.5975 | 8.763 GB |

Важно: это uniform-Q3 reference rows, не optimized mixed precision. Они показывают цену pruning, но не являются final candidates.

### Уменьшение top-k

Использованы существующие локальные layer-level measurements Phase 2B, а не aggregate surrogate:

| layer | top6 renormalized error | top4 renormalized error |
|---:|---:|---:|
| 0 | **0.1821** | **0.4227** |
| 10 | **0.3282** | **0.6613** |
| 39 | **0.2618** | **0.5657** |

Вывод: cheap top-k reduction — **NO-GO**. Даже top6 даёт 18–33% direct layer-level routed-output error в measured layers; top4 ещё хуже. Это не end-to-end measurement, но достаточно сильный negative screen.

## Part 3 — precision screen

Mean activation-weighted relative error по всем 10,240 experts:

| precision surrogate | logical effective bits/param | mean relative squared error | mean relative RMS |
|---|---:|---:|---:|
| ternary TWN group128 | 1.70996 | 0.19924 | **0.44622** |
| q2 nonuniform group128 | 2.12500 | 0.12121 | **0.34798** |
| q3 affine group128 | 3.25000 | 0.04976 | **0.22298** |
| q4 affine group128 | 4.25000 | 0.01086 | **0.10413** |

Выводы:

1. При этих surrogate codecs q2-nonuniform лучше ternary по ошибке за дополнительные ~0.415 bit/param.
2. Ternary всё ещё полезен как минимальный-cost baseline, потому что bit-packed logical cost ниже 2 bits.
3. Даже q3 имеет большую first-order local error; нельзя называть это lossless.
4. Результаты не являются bit-exact IQ2/Q3_K/Q4_K measurements.

## Part 4 — strict ≤10 GB combinations

Общий strict accounting:

- non-expert excluding MTP: **2.931160 GB**;
- VQ4D logical PLE: **2.560057 GB**;
- expert budget для total ≤10 GB: **4.508783 GB**;
- scalar2 PLE: **5.440122 GB**;
- expert budget при scalar2: **1.628719 GB**.

Точного одинакового byte count для всех arms не существует из-за неделимости expert count и greedy bit allocation. Поэтому сравнение сделано при одном и том же strict budget; optimized rows почти полностью его насыщают.

| arm | best/max strict configuration | nominal total | surrogate squared error | verdict |
|---|---|---:|---:|---|
| A. только pruning, BF16 experts | **17 experts/layer** при VQ4D PLE | 9.769 GB | **0.60463** | катастрофический pruning по surrogate; NO-GO |
| B. только mixed precision, 256 experts | невозможно: даже all-ternary E256 требует **6.885 GB experts** | >12.37 GB | — | **infeasible under strict10** |
| C. pruning + mixed precision | **E128 global-energy** или **E160 layer-relative** | 9.9999 GB | **0.15953 / 0.19794** | best surrogate direction, but unvalidated |
| D. pruning + PLE compression, uniform Q3 | **88 experts/layer** при VQ4D PLE | 9.990 GB | **0.27159** | хуже C при том же strict budget |
| A при scalar2 PLE | minimum top8-compatible BF16 arm — **8 experts/layer** | уже **2.013 GB experts > 1.629 GB budget** | — | **infeasible under strict10** |
| D при scalar2 PLE | **31 experts/layer** uniform Q3 | 9.956 GB scalar2 accounting | **0.52155** | scalar2 PLE съедает слишком много budget |
| C при scalar2 PLE | **48 experts/layer** mixed | 9.99995 GB scalar2 accounting | **0.42250** | возможно по размеру, но намного хуже VQ4D-budget frontier |

### Два leading C candidates

| candidate | allocation | objective/result |
|---|---|---|
| **E128 global-energy** | 3003 ternary, 1032 q2, 473 q3, 612 q4; 2.2395 avg bits | best global surrogate squared error **0.15953**, RMS **0.39941** |
| **E160 layer-relative** | 5332 ternary, 1011 q2, 42 q3, 15 q4; 1.7916 avg bits | global squared error **0.19794**, RMS **0.44491**; лучше layer-balanced/worst-layer behavior |

Почему нет однозначного winner:

- global-energy objective отдаёт больше bits layers с большой absolute activation energy и выбирает E128;
- layer-relative objective выбирает E160 и даёт лучший worst-layer surrogate;
- true end-to-end sensitivity может не совпадать ни с одной из этих scalar objectives;
- rerouting compensation may reduce pruning cost, но error propagation may increase final damage; текущий surrogate не является strict upper/lower bound.

## Рекомендация

1. **Не считать результат production-ready.** Нет доказанного сочетания pruning+precision с сохранением качества при ≤10 GB.
2. Если проводить следующий validation experiment, брать два candidates, а не один:
   - **E160 layer-relative mixed** — conservative primary candidate;
   - **E128 global-energy mixed** — nominal surrogate winner.
3. Не уменьшать top-k ниже8 без retraining evidence.
4. Не использовать scalar2 PLE как strict10 base, если цель — сохранить expert capacity: scalar2 оставляет только 1.629 GB experts и ведёт к E48/E31-class pruning. VQ4D logical PLE необходим для competitiveness, но его quality impact сам по себе остаётся недостаточно доказанным Phase 2C.
5. Не повторять similarity/merge experts. Здесь использованы только importance pruning и per-expert precision allocation.

## Что необходимо для честного pass/fail

Minimum validation protocol:

1. Собрать per-token router traces с expert ids и router probabilities на domain-stratified calibration mixture.
2. Реализовать masked-router runtime/checkpoint conversion, где removed experts действительно excluded и routing probabilities renormalized among survivors.
3. Измерить full-model baseline и candidates на одинаковых prompts:
   - token-level KL/log-prob degradation;
   - WikiText plus code/math/multilingual/long-context probes;
   - catastrophic per-domain worst case, не только mean.
4. Сравнить E160-layer-relative и E128-global-energy при одинаковом logical storage и при одинаковом реальном serialized GGUF size.
5. Только после этого решать, нужен ли calibration fine-tuning/router adaptation.


## Воспроизведение

```bash
python3 research/phase3/cpu3/run_phase3_experiments.py --workers 6 --resume
python3 research/phase3/cpu3/analyze_phase3_results.py
```

Скрипт ожидает verified public imatrix в `/home/ubuntu/data/imatrix_unsloth.gguf_file` и streaming access к pinned HF revision. Он читает только нужные expert tensors по HTTP range requests и не материализует полный checkpoint. Raw `expert_weight_metrics.jsonl` является regenerable intermediate и не включён в deliverable set.

## Файлы

- `EXPERT_IMPORTANCE.csv` — per-expert frequency, influence proxy, exclusion proxy, entropy и unavailable-flags.
- `PRUNING_RESULTS.csv` — pruning grid и measured top-k rows.
- `MIXED_PRECISION.csv` — uniform references, strict budget allocations, A/B/C/D comparison rows.
- `BEST_ALLOCATION.csv` — explicit per-layer/per-expert precision assignment for the two leading validation candidates.
- `analysis_summary.json` — machine-readable diagnostics and best rows.
- `run_phase3_experiments.py` — CPU streaming metrics generation.
- `analyze_phase3_results.py` — deterministic analysis/allocation/CSV generation.
