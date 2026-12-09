# Phase 8 decision — deployable variable-rate PLE handoff

**Verdict: INCONCLUSIVE for end-to-end quality GO; GO only for bounded GPU runtime evaluation handoff.** Это не KLD/PPL evidence. Основной deliverable — exact, compact, reproducible runtime specification и test vectors для существующего mixed-rate candidate.

## Evidence boundary

- **MEASURED here:** exact vector roundtrips, stratified/teacher bounded-row reconstruction errors, external format pack/dequant behavior, runtime artifact sizes.
- **MEASURED inherited:** Phase7 validation local gated-PLE output metrics and PR27 controlled-surrogate KLD; neither is full BF16 end-to-end evidence.
- **ANALYTICAL:** packed payload sizes, bitmap/rank layout and exact quota byte totals.
- **PROJECTED:** full-table selected fractions, expected bytes and sampling uncertainty inferred from 1,024 stratified random rows per head.
- **NOT MEASURED:** mixed-rate KLD/PPL, autoregressive quality, full BF16 model quality, exact full-table allocation bitmap.

## Что готово

- exact CPU reference и compact artifacts для combined frequency+sensitivity at 7%,10%,20%,42% plus equal-byte random controls;
- exact n-gram row lookup, BF16 scalar semantics, allocation scoring, thresholds и token/row test vectors;
- runtime handoff не требует full materialization 160M-row table;
- structural/exact validation: **17/17 passed** locally (`results/phase8/ple_deployment/PHASE8_AUDIT.json`); a minimal committed-artifact checkout runs one check fewer because the optional ignored 16,384-row random artifact is absent. External format Python ports bit-exact против committed C harness на 128 deterministic rows.

## PR27 measured context and semantics

PR27 controlled surrogate (`IQ3_XXS core + exact BF16 PLE`, не full BF16 model) measured mean/max domain KLD: Scalar1 **0.09927/0.19687**, Scalar1+frozen rank16 **0.11188/0.25298**, Scalar2 **0.07354/0.17376**. Поэтому rank16 excluded from this handoff. Эти числа являются PR27 evidence boundary, not a new Phase8 measurement.

PR27 Scalar1/Scalar2 hook совпадает с CPU reference по centers, boundaries, BF16 rounding, head layout и canonical float64 scale accumulation. Однако текущий hook получает только embedding tensor и не имеет row ids/counts, поэтому **не может реализовать combined mixed-rate selector** без `ggml_map_custom2` или эквивалентного row-id side-channel. Это блокер интеграции, не ошибка scalar quantization.

## Global rate allocation

Fixed frozen threshold дает estimated full-table fraction близко к target, но не exact. Оценка использует exact census всех calibration-observed rows и per-head stratified random sample только для unseen rows:

| target | estimated combined fraction | 95% CI bytes | head min/max | cross-split rate abs diff |
|---:|---:|---:|---:|---:|
| 0.07 | 0.070028 | 3070662173–3090519783 | 0.0304/0.1125 | 0.011225 |
| 0.1 | 0.100001 | 3145687001–3168961924 | 0.0470/0.1536 | 0.004631 |
| 0.2 | 0.199987 | 3397970075–3428616630 | 0.0949/0.3207 | 0.016592 |
| 0.42 | 0.419972 | 3958391671–3994544878 | 0.2111/0.6237 | 0.019384 |


Интервал — conditional sampling uncertainty fixed threshold для unseen rows; hot-row inclusion exact. Поскольку threshold fitted on same random sample, central estimate близко к target by construction; он не включает threshold-refit uncertainty. Cross-split diagnostic показывает дополнительную rate instability порядка 0.0045–0.0193 fraction, поэтому для production byte budget нужен offline exact quota selection. Для GPU diagnostic fixed threshold допустим, но random и combined arms имеют одинаковый nominal, не гарантированно identical exact bytes.

Head-level allocation highly nonuniform: at 42% target, head fractions range approximately 0.2111–0.6237. Это measured property score distribution, не validation tuning. `sensitivity_only` — allocation decomposition diagnostic; его validation-quality columns intentionally blank, потому что Phase7 не измерял этот selector функционально.

## Quality/rate curves: domains and rare/unseen strata

Ниже unweighted mean across seven domain means и max domain mean; полные position-aligned rows в `PLE_GLOBAL_DOMAIN_RATE.csv`.

| target | selector | all mean | all max-domain | majority-unseen mean | majority-unseen max-domain |
|---:|---|---:|---:|---:|---:|
| 0.07 | random | 0.414138 | 0.431100 | 0.410160 | 0.438146 |
| 0.07 | combined_frequency_sensitivity | 0.368759 | 0.415789 | 0.396044 | 0.425312 |
| 0.1 | random | 0.408895 | 0.425828 | 0.404688 | 0.432900 |
| 0.1 | combined_frequency_sensitivity | 0.361817 | 0.407413 | 0.387259 | 0.415895 |
| 0.2 | random | 0.389726 | 0.406997 | 0.385036 | 0.413456 |
| 0.2 | combined_frequency_sensitivity | 0.342726 | 0.384488 | 0.363150 | 0.393424 |
| 0.42 | random | 0.348877 | 0.362566 | 0.344787 | 0.369369 |
| 0.42 | combined_frequency_sensitivity | 0.307010 | 0.338618 | 0.319396 | 0.347235 |

Combined улучшает local output error также в majority-unseen stratum, но margin меньше, чем на all positions; это не end-to-end evidence.

## External llama-modchip formats on identical bounded BF16 rows

| method | bytes/row | random mean relL2 | random p90 |
|---|---:|---:|---:|
| Scalar1 | 18 | 0.600642 | 0.632271 |
| Scalar2 | 34 | 0.340152 | 0.369230 |
| Signed-Q2_0 | 36 | 0.715594 | 0.781226 |
| VQ3_64 | 48 | 0.207956 | 0.221965 |
| Scalar3 constrained | 50 | 0.183687 | 0.205408 |
| Scalar4 constrained | 66 | 0.096174 | 0.107879 |

Signed-Q2_0 существенно хуже Scalar2 при большем размере и не является кандидатом. VQ3_64 лучше Scalar2, но хуже Scalar3 при почти том же размере; поэтому нет local reconstruction reason переносить этот format в mixed-rate PLE. Это не отрицание их published MMLU/PPL на другой интеграции — те числа здесь не использовались.

## Constrained multi-rate extension

At equal added-bit budget 0.2 bits/row, validation-unseen mean relative L2: binary Scalar1/2 **0.544896**, concentrated Scalar1/3 **0.554216**, concentrated Scalar1/4 **0.563200**. Concentrating bits improves hot/seen mean but worsens unseen rows because fewer rows receive any upgrade. Поэтому multi-rate не рекомендуется как default перед end-to-end validation simple mixed1/2.

## Required next measurement

GPU-agent может начинать bounded runtime evaluation после exact vector pass. Recommended arms: combined 7%,10%,42% plus equal-byte random controls; 20% как middle ablation. Если combined не улучшает KLD относительно random equal-byte, variable-rate direction закрывается без дальнейшей оптимизации.

## Files

- Runtime spec: `research/phase8/ple_deployment/PLE_RUNTIME_SPEC.md`
- Frozen config: `results/phase8/ple_deployment/FROZEN_SELECTOR_CONFIG.json`
- Test vectors: `results/phase8/ple_deployment/MIXED_RATE_TEST_VECTORS.npz`
- Global rates: `results/phase8/ple_deployment/PLE_GLOBAL_RATE.csv`, `PLE_GLOBAL_DOMAIN_RATE.csv`
- Uncertainty: `results/phase8/ple_deployment/ALLOCATION_UNCERTAINTY.json`
- External formats: `results/phase8/ple_deployment/EXTERNAL_FORMAT_RATE.csv`
- Multi-rate diagnostic: `results/phase8/ple_deployment/MULTIRATE_CONSTRAINED.csv`
- Physical accounting: `results/phase8/ple_deployment/PHYSICAL_LAYOUT.json`
- PR27 scalar semantics audit: `results/phase8/ple_deployment/PR27_SEMANTICS_AUDIT.json`
