# Phase 6 — Downstream Loss-Aware Compression and End-to-End Validation PLAN

## Зафиксированная цель

Определить, как ошибки routed mixture output одного слоя влияют на downstream hidden states и final logits, и насколько local relative L2 предсказывает model-quality degradation. Это diagnostic isolated intervention study, а не integrated codec validation и не autoregressive generation proof.

## Предварительно зафиксированные controls и gates

До чтения результатов фиксируются следующие gates:

1. **Runtime control gate:** zero-perturbation positive control должен совпасть с baseline: mean token KLD ≤1e-6, mean |ΔNLL| ≤1e-6, top1 agreement =1.0 в пределах numerical tolerance. Иначе harness INVALID.
2. **Sensitivity sanity gate:** хотя бы один nonzero perturbation должен дать mean KLD >1e-5, иначе harness считается недостаточно чувствительным/INVALID для directional conclusions.
3. **Directional evidence gate для Experiment 2:** Experiment 2 разрешён только если при одинаковой local perturbation magnitude хотя бы два directions отличаются по mean KLD минимум в 2 раза на одном layer и это различие воспроизводится на aggregate и majority domains. Иначе loss-aware direction selection для compression считается unsupported в данном screen.
4. **Magnitude response check:** исследуется dependence KLD/ΔNLL от local relative L2. Не предполагается заранее linear/power law; фиксируются measured ratios и domain tails.
5. **Coverage gate:** primary screen должен включать минимум 5 из 7 heldout domains. Если coverage меньше, результат INCONCLUSIVE.
6. **Layer scope:** минимум middle layer 10. Late layer 39 исследуется только если harness stable и GPU budget позволяет.
7. **PLE gate:** для Scalar1+rank16 controlled validation требуется mean domain KLD ≤0.03 и max domain KLD ≤0.05. Если корректный runtime correction/projection patching или adapter artifacts недоступны, результат явно BLOCKED, а не local-error substitute.

## Методические ограничения

- Не скачивать полный BF16 checkpoint.
- Использовать controlled `IQ3_XXS core + exact BF16 PLE` runtime. Это не BF16 teacher evidence.
- Любой teacher-forced residual replay помечать isolated intervention.
- Не сравнивать незаметно разные BF16/IQ3 references. Основной baseline — identical controlled runtime without intervention; baseline discrepancy фиксируется отдельно как limitation.
- Сохранять E256/top8; не удалять experts.
- Test corpus строится только из final-20% reserved test slices Phase 5. Calibration/validation Phase 5 не используются.
- Experiment 2 не запускать, если directional evidence gate не выполнен или не хватает budget.
- Experiment 3 не запускать без adapters и корректного byte-safe patching harness.
- GPU budget initial GPU-related execution максимум 15 минут. Tesla T4 measurements не являются RX570 evidence.

## Metrics

Primary per intervention/layer/magnitude/domain:

- mean/median/p90/max token KLD против identical baseline;
- mean ΔNLL и PPL ratio;
- top1 agreement;
- downstream hidden-state relative L2, если harness может корректно capture without changing computation;
- wall time/peak VRAM.

Evidence labels: MEASURED для runtime intervention outputs; SURROGATE относительно full BF16 teacher; ANALYTICAL для exact perturbation norm algebra; PROJECTED только для масштабирования.

## План experiments

1. Experiment 0: audit CUDA/processes/runtime commit/artifact hashes/disk, freeze independent test corpus.
2. Experiment 1: local llama.cpp research patch for controlled routed-mixture perturbation at target layer; validate identical and zero controls; run matched-norm deterministic pseudo-random directions and compression-residual-inspired/replay directions where implementation is correct.
3. Experiment 2: только при directional evidence gate — small diagnostic compression comparison at identical physical bytes.
4. Experiment 3: проверить PR19 `embed_lowrank16_row` prerequisites; если correct harness/artifacts отсутствуют — BLOCKED.
