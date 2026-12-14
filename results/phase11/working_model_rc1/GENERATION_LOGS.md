# Phase 11 — generation logs

Новые generation runs не выполнялись, потому что integrated RC1 artifact отсутствует и тратить остаток GPU на несуществующий/заведомо failed candidate нельзя.

В `results/phase11/working_model_rc1/generation_logs/` сохранены actual bounded paired generation logs из Phase9 controlled surrogate:

- exact BF16 PLE vs Scalar1 PLE;
- prompts: `What is the capital of Poland?`, `Compute 17+25.`;
- greedy/temp0, 32 generated tokens, controlled IQ3+exact-BF16-PLE surrogate;
- это **не** joint compact-model generation и **не** full ability benchmark.

Phase9 measured summary: capital outputs were identical within 32 tokens; arithmetic outputs diverged after 32 chars, scalar1 closed reasoning while exact output differed. Generation TPS values около 12.5–16.8 on Tesla T4 are diagnostic only and are not RX570 evidence.

No mathematics/coding/multilingual/vision/long-context release benchmark was run because there is no runnable integrated candidate. Running those categories only on the surrogate would not validate RC1.
