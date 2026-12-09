# Phase 5 — Training-Aware PLE Error Compensation: PLAN

## Статус

План записан до запуска compensation experiments. Пороги не подбираются постфактум.

## Вопрос

Можно ли вместо восстановления исходной BF16 PLE row адаптировать projections/compact correction/downstream functional components так, чтобы модель правильно использовала уже сжатые Scalar1/Scalar2 representations?

Целевой GO пользователя:

- PLE + compensation + metadata ≤ 2.9 decimal GB;
- mean domain KLD ≤ 0.03;
- max domain KLD ≤ 0.05;
- отсутствие catastrophic degradation на rare/unseen contexts.

Полный controlled end-to-end harness из PR #15 требует локальных artifacts, которых нет на этой VM: IQ3_XXS core GGUF, BF16 PLE GGUF и собранного `llama-perplexity`. Они не будут скачиваться. Поэтому максимально возможный verdict этого CPU-only исследования — **INCONCLUSIVE для end-to-end GO**, даже если bounded functional screen положителен. IQ3 surrogate не называется полной BF16 моделью.

## Что является teacher

1. Original BF16 PLE rows из pinned checkpoint `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, fetched by HTTP range reads.
2. Exact architecture PLE injection реализуется по опубликованному `transformers` reference `Qwen4MoeTextPLELayer`:
   - 16 PLE rows/token concatenated в `2048`;
   - `key_proj [8192,2048]`, `value_proj [2048,2048]`;
   - per-stream RMSNorm `norm_key`, `norm_query`, `norm_conv`;
   - signed-square-root gate;
   - gated value + dilated depthwise convolution;
   - output добавляется к hyper-connection stream перед layer-1 attention.
3. Для hidden-state matching входной hyper-connection stack `R` перед PLE вычисляется из реальных checkpoint weights через bounded partial forward embedding + layer 0. Это не synthetic Gaussian input. Реализация CPU/float32 является approximation к BF16 runtime и будет помечена как bounded functional screen, а не полный model inference.

## Data split и leakage policy

Домены: English, Russian, Polish, Math, Python, JavaScript, JSON/tool.

Для каждого существующего 2048-token probe текст делится пополам до tokenization выборки:

- первая половина: calibration;
- вторая половина: validation/heldout.

В bounded screen используются первые 256 tokens каждой половины. Итого максимум 1792 calibration positions и 1792 validation positions. Validation не используется для обучения, подбора ranks, epochs, coefficients, frequency selection или thresholds. Test не используется.

Для каждого домена и union сохраняются:

- input SHA256, token counts;
- unique row counts;
- overlap calibration/validation;
- отдельные метрики seen-in-calibration, unseen-in-calibration и singleton rows.

## Student representations

- Scalar1-RMS: BF16 per-row RMS scale + 1 bit/component Lloyd centers из Phase 2/4; physical 18 bytes/row включая scale/codes/layout accounting.
- Scalar2-RMS: то же с 2 bits/component; physical 34 bytes/row.

Они не заменяются Multi-Hash, neural dictionary или sparse-row reconstruction.

## Compensation variants

A. `none`: quantized PLE без compensation.

B. `proj_full_ls`: dense retrained `key_proj`/`value_proj` by calibration-only ridge least squares against teacher key/value projection outputs. Это linear functional-output matching; retrained matrices заменяют уже существующие projection tensors, поэтому не являются дополнительным PLE payload. Compact adapters оцениваются в явно хранимом BF16 виде; optional foldable-minimum bytes отчитываются отдельно, потому что линейные input-side corrections математически можно слить в replacement projections.

C. Compact residual correction после lookup/projection:

- `embed_lowrank16_row`: input-side low-rank linear correction `Eq + (Eq V)U` rank 16, trained только на row reconstruction;
- `embed_lowrank16_out`: та же rank-16 architecture, trained against exact local PLE hidden-output error. Сравнение этих двух вариантов является прямым bounded test sensitivity-aware downstream training versus row reconstruction.

D. Downstream functional adaptation с минимальным числом параметров:

- `lora4_affine`: rank-4 output-side LoRA adapters для key/value projections plus per-channel scale/bias for key/value and output gain, calibration-only bounded end-to-end PLE-output training.

Fixed training protocol, chosen до просмотра validation results: Adam, lr 0.01, 150 full-batch epochs, weight decay 1e-4, MSE normalized by mean teacher output energy. Dense least squares использует ridge lambda=1.0. Validation не используется для stopping или hyperparameter selection. Если fixed-budget optimization numerically unstable или не сходится, это фиксируется как результат, а не скрывается. Deployment evaluation использует BF16-rounded replacement/folded weights, потому что byte accounting предполагает 2 bytes/parameter; float32 shadow weights не считаются physically deployable.

## Sensitivity-aware quantization analysis

Отдельно измеряется covariance/Gram weighting `P^T P` для concatenated `key_proj/value_proj`; quantization error сравнивается в row-L2 и downstream projection metric. Это проверяет, какие направления реально значимы для вычислительной функции. Student Scalar1/2 не переобучаются на validation.

## Metrics

Для каждого method x scalar bits x domain x split/stratum:

- relative L2 of concatenated PLE embedding;
- relative L2 of key projection output;
- relative L2 of value projection output;
- relative L2 of exact local PLE injection output;
- mean/median/p90/max token-position output error;
- physical bytes: PLE payload + compensation + metadata;
- trainable parameter count;
- calibration-only training diagnostics.

Raw row-level/position-level measurements сохраняются в compressed local cache, а aggregate CSV/JSON коммитятся. В репозиторий не коммитятся weights, большие activation caches или checkpoint shards.

## Evidence labels

- MEASURED(architecture-weighted local functional screen): values computed from real checkpoint weights, real texts, real PLE rows and bounded exact partial forward.
- PROJECTED(full-table physical bytes): exact arithmetic layout scaling to 160,003,584 rows.
- ANALYTICAL: parameter/storage algebra.
- SURROGATE: any relationship to full-model KLD/PPL, because full end-to-end quality is not measured here.

Никакой bounded screen результат не называется end-to-end validation.

## Pre-registered interpretation

Positive screen только тогда осмыслен, если compensation уменьшает heldout injection-output error относительно `none` без ухудшения unseen/singleton strata и без physical budget overflow. Даже в этом случае финальный verdict остаётся INCONCLUSIVE до controlled KLD/PPL patch evaluation. Negative screen является NO-GO для training-aware compensation в данной формулировке, но не доказывает невозможность всех возможных fine-tuning методов.
