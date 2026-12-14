# Phase14 Agent4 — eval protocol (предрегистрация до candidate selection)

Статус: **frozen screening protocol**. Это не final proof parity.

## Evidence boundaries

- Controlled runtime `IQ3_XXS core + external PLE replacement` является surrogate/intervention harness, не original full-BF16 model и не integrated packed codec.
- Tesla T4 измерения не являются RX570/Polaris speed evidence.
- Старые 7 chunks (`phase8_balanced_corpus`) используются только как calibration/screen для сравнения с PR50; final independent closed test пока не создан.
- Original parity не может быть PASS на surrogate alone; без full BF16 teacher всегда `UNVERIFIED`.
- Partial/on-demand replacement rows — diagnostic, не complete <=10GB artifact.

## Fixed comparison screen

Первый discriminating screen повторяет PR50 byte-exact conditions: same corpus SHA256, sequential positions, context/chunk512, seed20261210, exact BF16 control, strict full coverage, no missing-row fallback. Gates diagnostic: mean-domain KLD≤0.03, worst-domain≤0.05, paired PPL ratio≤1.05; они не являются universal intelligence theorem.

Metrics: mean-domain/pooled/worst-domain KLD, top1 agreement, paired bootstrap/CI, exact-control corrected PPL, strict autoregressive generation only after downstream screen.

## Independent evaluation policy

Перед candidate selection нужны document- и chunk-disjoint train/calhold/selection/test splits, source hashes, exact/approx dedup, contamination audit и закрытый final test. Для scaling KD используются stratified nested document subsets, не first-N language chunks. Validation/test не используются для training/fitting.

## Release gates

`RUNNABLE`, `SIZE_PASS`, `QUALITY_SCREEN_PASS`, `ORIGINAL_PARITY_PASS`, `SPEED_PASS_SINGLE`, `VISION_PASS`, `PARALLEL10_PASS`, `SPEC_EXACT_PASS` независимы. `RELEASE_GO` только если все required gates PASS. Иначе публикуется best usable Ready fallback и точный measured blocker.
