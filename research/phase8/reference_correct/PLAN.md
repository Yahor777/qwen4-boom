# Phase 8 PLAN — reference-correct replacement and mixed-rate PLE validation

Зафиксировано до получения результатов Phase 8.

## Цель

Проверить, сохраняются ли выводы Phase 7 после устранения reference mismatch в expert replacement, и проходит ли frozen mixed-rate Scalar1/Scalar2 PLE allocation end-to-end controlled gates на независимом balanced corpus.

## Evidence boundaries

- Controlled runtime: `IQ3_XXS core + exact BF16 PLE`, кроме явно изменяемого PLE codec arm.
- Все teacher-forced replay результаты являются isolated intervention, не integrated codec и не autoregressive generation validation.
- BF16 expert replacement внутри остального IQ3 runtime не называется full BF16 teacher.
- Tesla T4 является research evidence только для controlled screen; это не RX570 performance evidence.
- Validation/test данные не используются для selector fitting, quantization training или tuning.

## Predefined gates

### Reference-correct replacement

Positive control:

- `zero_control`: mean token KLD <= 1e-4, top1 agreement >= 0.999, hidden probe mean exactly/numerically zero.
- `native_iq3_replacement`: mean token KLD <= 1e-4, top1 agreement >= 0.999, perturb norm exactly/numerically zero.

Informative comparison:

- `bf16_expert_replacement`: измеряет discrepancy между original BF16 expert functions и native IQ3 runtime expert functions на identical inputs/router ids/probabilities.
- `actual_qmoe_replacement` и `direct_int4_replacement`: residual defined as `candidate - native_IQ3` without artificial rescaling.

Direction benefit requires actual compressed downstream mean domain KLD materially below BF16 replacement discrepancy and clearly below equal-rate/random control interpretation; numeric pass/fail quality gate is not preclaimed because no prior reference-correct measurement exists.

### Mixed-rate PLE

Primary gate remains:

- mean domain KLD <= 0.03;
- max domain KLD <= 0.05.

Primary candidates:

- frozen calibration-only `combined_frequency_sensitivity` at nominal 7%, 10%, 42% Scalar2 rows, without rank16;
- equal-byte deterministic random allocation controls at the same nominal fractions;
- Scalar1/Scalar2 endpoint controls where budget permits.

Balanced evaluation: each domain is tokenized/evaluated separately with the same scored positions per domain where tokenizer length permits. Polish must not receive only a small residual slice.

### Width-adaptive candidate

Validate only if a frozen validated candidate artifact is already published by CPU Agent2/PR26 or another CPU branch. Otherwise BLOCKED; no GPU repetition of CPU oracle work.

## GPU budget

Initial GPU-related execution cap: 15 minutes wall-clock-equivalent research measurement time. CPU preprocessing, artifact construction, analysis, tests and documentation are separate. If budget is insufficient, priority order is: reference-correct layer10 replacement first, mixed-rate PLE validation second, width-adaptive candidate third.

## Required artifacts

- `REFERENCE_CORRECTNESS.json`
- `EXPERT_REPLACEMENT.csv`
- `MIXED_PLE_VALIDATION.csv`
- `TOKENWISE_LOGITS_QUALITY.csv`
- `ROUTER_CHANGES.npz`
- `RESIDUAL_MANIFEST.json`
- `DATA_AUDIT.json`
- `GPU_ENVIRONMENT.json`
- `REPRODUCE.md`
- `DECISION.md`

Large model/residual tensors are not committed; compact CSV/NPZ/JSON artifacts and deterministic regeneration commands are committed.
