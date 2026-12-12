# Phase 2B: PLE mixed precision

## Цель и ограничения

Screening target: PLE ≤3.5 decimal GB with relative validation PPL increase ≤1% vs BF16 PLE on the same IQ3_XXS core. This is not a proof of full model capability preservation.

Surrogate patching measures numerical quality only. It does not measure final bitpacked file size exactly, metadata overhead, decode speed or alignment. BF16 rows were restored exactly after every run.

Reference validation results from Phase 2 on 2048 tokens:

- BF16 PLE: 4.4655 ± 0.3203;
- scalar Lloyd 1-bit everywhere: 4.5926 ± 0.3315 (+2.85%);
- scalar Lloyd 2-bit everywhere: 4.5161 ± 0.3220 (+1.13%).

The uncertainty values are unpaired and large; absence/presence of small differences is not statistically decisive.

## Tested head-level mixed allocations

Three 2-bit heads out of sixteen, all remaining rows 1-bit, gives almost exactly 21 bytes/row and about **3.360 decimal GB** logical payload before metadata/alignment.

| 2-bit heads | validation PPL | delta vs BF16 | interpretation |
|---|---:|---:|---|
| 0,1,2 (bigram heads) | 4.5872 | +2.73% | tiny improvement vs all-1-bit, far above target |
| 8,9,10 (trigram heads) | 4.6264 | +3.60% | worse than all-1-bit in this noisy bounded run |
| 0,8,9 mixed | 4.6231 | +3.53% | worse than all-1-bit in this noisy bounded run |

The differences among mixed allocations are small relative to the unpaired uncertainty, but none approaches the ≤1% screening target. Head-level allocation alone is not a validated solution.

## Frequency limitation

Calibration trace contains only about 0.9M unique rows, while the full table has 160.003M rows. A frequency-only mixed-bit allocator fitted on this sample cannot meaningfully assign the budget across the global tail: most validation rows are absent or rare in calibration. This is evidence against trusting small-corpus frequency allocation, not evidence that large-corpus frequency cannot help.

## Statistical and coverage gaps

Not yet completed:

- paired per-window baseline-vs-candidate comparisons;
- Python/JavaScript/math/tool-call/multilingual evaluation;
- long-context evaluation;
- projection-sensitive row importance;
- exact bitpacked storage/decode implementation.

These are required before accepting any PLE ≤3.5 GB claim. Current head-level result should be treated as a negative cheap screen, not proof that adaptive row-level mixed precision cannot work.

## Decision

**NO-GO for the tested scalar/head-level low-bit PLE family.** The tested ≤3.36 GB allocations do not meet the ≤1% screening target, and even 5.44 GB all-rows 2-bit PLE causes severe hidden math-domain degradation. Row/group-level adaptive precision remains mathematically possible but lacks evidence and must not be claimed.

## Broader small-domain screen for heads 0,1,2

Six small 2048-token domain probes were generated reproducibly: Python source, JavaScript source, Russian Wikipedia, Polish Wikipedia, English math text, and deterministic JSON/tool-like records. These are numerical PPL probes only, not execution correctness or capability benchmarks.

Completed results:

| domain | BF16 PLE PPL | mixed h012 PPL | relative change |
|---|---:|---:|---:|
| JavaScript | 2.1541 | 2.1394 | -0.68% |
| JSON/tool-like | 1.0691 | 1.0657 | -0.32% |
| math | 3.5519 | 4.4792 | +26.11% |
| Polish | 5.2514 | 5.2974 | +0.88% |
| Python | 2.2821 | 2.2733 | -0.39% |
| Russian | 7.2866 | 7.3437 | +0.78% |

Small negative differences are within noise/artifact effects and must not be interpreted as improvement. The math result is a major warning: average WikiText degradation hid severe domain-specific degradation. Even if later runs reduce this estimate, head-level 1/2-bit allocation cannot currently be considered safe.

Scalar ablations on the math probe isolate the cause:

| PLE variant | math PPL | change vs BF16 |
|---|---:|---:|
| BF16 | 3.5519 | reference |
| scalar 2-bit all rows | 4.1102 | +15.72% |
| scalar 1-bit all rows | 4.6420 | +30.70% |
| mixed heads 0,1,2 | 4.4792 | +26.11% |

Thus even all-rows 2-bit PLE, which showed only +1.13% WikiText validation degradation, produces severe math-domain degradation. This strongly rejects relying on aggregate WikiText as evidence of no hidden quality loss. It also indicates that improving a subset of rows to 2-bit does not fix the dominant low-bit error mechanism for math tokens.
