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

**INCONCLUSIVE/NO-GO for head-level mixed precision.** The tested ≤3.36 GB allocations do not meet the ≤1% screening target. Row-level adaptive precision remains mathematically possible but lacks evidence and must not be claimed.
