# Phase 9 — Agent4 Handoff

Задача GPU-agent: только falsification/validation candidate, не новый training.

## Candidate

`compactscale_head_codebook256_mixed6_frequency_joint`, format `qwen4-ple-compactscale-mixed6-v1`.

- exact nominal PLE storage **2,894,923,104 bytes = 2.894923104 decimal GB**
- upgrade fraction **6%**, nominal rows **9,600,215**
- selector threshold **1.831162929534912**
- random equal-byte control threshold **0.06**

## Files

- `COMPACT_MIXED6_SELECTOR.json` SHA256 `43b99993bd30280cab1239b3f442e79a79be76381b076bbbe04338cc8f67b0eb`
- `COMPACT_SCALE_CODEBOOKS_BF16.bin` SHA256 `07b1c5c44f57412b32ba711070b664233978d488aaa9838b138049ce9bf2709a`
- `COMPACT_MIXED6_TEST_VECTORS.npz` SHA256 `6966778d0a175d41c694497ba31273c718170e0a3955cce3a07b6081b79a8989`
- base Phase8 artifacts: `CALIBRATION_COUNTS.npz`, `RUNTIME_GRAM_BLOCKS.npz`, row lookup rules и strict arithmetic из PR31/PR30.

## Required pre-inference verification

1. Проверить exact nested sign+magnitude codec на каждом row в `COMPACT_MIXED6_TEST_VECTORS.npz`.
2. Проверить scale index -> BF16 centroid decode.
3. Проверить combined/random assignment bits.
4. Проверить row-id lookup включая boundary vectors из Phase8.
5. Только после bitwise pass запускать model evaluation.

## Evaluation arms

- existing exact BF16 PLE control if available;
- Scalar1 and Scalar2 PR27/PR30 controls;
- compact mixed6 frequency_joint;
- compact mixed6 random equal-byte control.

Нужны independent-domain mean/max KLD, rare/unseen strata, router/top-k behavior. Screening target remains mean-domain KL≤0.03 and max-domain KL≤0.05, but passing local screens is not proof of reasoning equality.

## Important negative prior

PR30 уже measured independent corpus: Scalar1 mean/max KL **0.376843/1.202737**, Scalar2 **0.145943/0.419446**, Mixed10 **0.343892/1.132273**. Поэтому compact mixed6 ожидается слабым и этот test является cheapest falsification, а не optimistic validation.
