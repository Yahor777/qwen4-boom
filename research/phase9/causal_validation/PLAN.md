# Phase 9 plan — causal validation, reference integrity and shared evidence

Этот план зафиксирован до нового GPU execution. Цель — не повторять compression sweeps, а установить, какие части прежних measurements являются reference artifacts, и получить causal/reusable evidence для CPU agents.

## Evidence boundaries

- Controlled runtime: `IQ3_XXS core + exact BF16 PLE`; это SURROGATE относительно full BF16 model.
- Teacher-forced single-layer replacement: isolated intervention, не integrated codec и не autoregressive generation validation.
- Tesla T4 measurements не являются RX570/Polaris performance evidence.
- Direct paired comparison означает сравнение candidate logits с logits соответствующего reference на одних и тех же token positions. Вычитание двух KL против IQ3 не используется как evidence.
- Все результаты маркируются MEASURED / ANALYTICAL / PROJECTED / SURROGATE / BLOCKED.

## Pre-registered priority order

1. Reference integrity и boundary/NLL anomaly.
2. Compact shared capture и direct BF16 replacement comparison.
3. PLE causal K/V/gate ablations.
4. Tail predictability из compressed-runtime-available features.
5. Generation/new candidates только если остаётся budget; иначе BLOCKED.

## Priority 0 gates

Reference integrity считается объяснённой только если выполнены все условия:

- deterministic alignment token dump ↔ corpus position подтверждён exact token identities;
- quantized stored-reference NLL сравнен с direct FP32/FP64 stable log-softmax NLL на заранее выбранных boundary и non-boundary positions;
- вклад clipping/quantization quantization reference формата измерен численно;
- показано, являются ли аномальные positions artificial boundary targets (`§`) и/или chunk reset positions;
- full metric, valid content-token metric и excluded boundary positions отчитываются отдельно, без молчаливого удаления точек.

Если direct comparison показывает, что reference path недействителен для основных KL measurements, новые quality experiments останавливаются и результат классифицируется BLOCKED.

Заранее выбранные positions: все scored boundary positions `pos % 512 == 510`, их ближайшие scored neighbors `pos % 512 == 509`, начало scored window `pos % 512 == 256`, плюс deterministic evenly spaced positions `300 + 512*d` внутри доступного corpus. Никакой selection по observed error.

## Priority 1 gates

Direct BF16 replacement comparison считается выполненной, если:

- BF16 single-layer replacement reference capture использует тот же corpus, positions, routing, dtype hook и downstream runtime, что compressed candidates;
- candidate logits сравниваются непосредственно с BF16 replacement reference на paired positions;
- native IQ3 comparison сохраняется отдельно;
- различие isolated intervention и integrated runtime явно сохранено.

## Priority 3 gates

PLE causal ablations считаются diagnostic oracle, не deployable format. Минимальный informative result:

- exact-K/exact-V control numerically воспроизводит exact PLE;
- quantized-K/quantized-V воспроизводит scalar1 или scalar2 semantic control на bounded sample;
- отдельно измерены quantized-key exact-value и exact-key quantized-value arms;
- gate change, key directional error, value error, final KLD/top1 и domain tails записаны.

Если correct graph factorization невозможно реализовать без изменения model semantics, эксперимент останавливается как BLOCKED, а не заменяется local embedding error.

## Stop conditions

- Не запускать новый GPU arm, если его conservative expected cost превышает remaining budget.
- Не использовать validation/test rows для selection/training/tuning.
- Не повторять Scalar1/Scalar2/mixed-rate sweeps из PR30.
- Не скачивать full BF16 checkpoint.
- Если capture требует больших tensors сверх разумного local budget, сохранить compact subset или вернуть BLOCKED.

## Expected decision output

`DECISION.md` ответит отдельно:

1. Является ли boundary/NLL anomaly reference artifact, boundary-target artifact или genuine model degradation.
2. Меняет ли direct BF16-reference comparison вывод Phase8 о QMoE/direct INT4.
3. Доминирует ли в PLE degradation key/gate corruption, value corruption или interaction.
4. Насколько tail errors предсказуемы из deployable compressed-runtime features.
5. Какие compact artifacts переданы CPU agents и какие layers остались BLOCKED.
