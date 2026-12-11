# PLAN — Phase 6 sensitivity-aware entropy-constrained expert coding

Дата: 2026-12-09. Branch: `devin/phase6-entropy-expert-coding`. CPU-only; GPU не используется.

## Заранее зафиксированные gates

Primary quality gate для перспективного strict low-bit candidate:

- mean joint routed relative L2 на disjoint validation ≤0.05;
- p90 ≤0.10;
- sufficient frequency coverage для measured scope;
- отсутствие catastrophic frequency/domain degradation;
- physical effective bits/original expert parameter ≤1.12 включая весь overhead.

Дополнительные требования:

- validation/test не используются для sensitivity estimation, quantization training, codebook training, bit allocation, residual selection или threshold tuning;
- test reserved для final reporting и не используется для выбора кандидата;
- original BF16 expert output является reference;
- partial coverage не считается full-model PASS;
- quantized mixture p90 и другие quantized metrics измеряются заново, а не наследуются от BF16 rows.

## Oracle interpretation

High-precision selective residual oracle является diagnostic, не deployable candidate, если positions/metadata делают его дороже budget. Он используется для оценки того, сколько ошибки связано с высокочувствительными weights/channels/groups/directions.

## STOP/GO interpretation

- NO-GO для tested implementation: если candidates около 1.12 bits catastrophically превышают quality gates.
- BLOCKED: если frequency/domain coverage недостаточен для вывода о representative MoE layer.
- INCONCLUSIVE: если negative bounded implementation не доказывает невозможность других entropy-constrained algorithms.
- GO невозможен без fused-feasible format, exact physical roundtrip/accounting и routed quality evidence.

## Subset plan

Используется layer 0 и тот же calibration-frequency top-32 expert subset, что в Phase 5, чтобы использовать уже captured real routed activations и existing HTTP-range cache. Это не importance allocation и не full-MoE claim.

Split:

- positions of each approximate domain: first 60% calibration, next 20% validation, final 20% reserved test.

Domain labels are SURROGATE: they are reconstructed by tokenizing the packaged capture corpus with the cached Qwen tokenizer, because the llama.cpp hook does not store per-row domain labels. Split is fixed before measurements and exact row overlap is zero. Capture contains only the first 1024 token positions, so domain coverage remains limited and will be reported explicitly.
