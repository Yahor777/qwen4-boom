# Teacher-logit-aware packed-correction pilot — bounded design (no large GPU spend yet)

Status: DESIGN ONLY, awaiting interaction-test signal. Scope deliberately minimal.

## Objective

For ONE layer (L10) and ONE quantization configuration (q3_K experts), learn a small
packed correction that reduces downstream teacher-logit divergence beyond what PTQ
achieves, with an exact byte ledger and no free uncounted parameters.

## Constraints from accumulated evidence

- Simple-grid rounding/optimization exhausted at 2/3bpw (H5b/c rejected) — the correction
  must not reparameterize the weight grid itself.
- Low-rank residual corrections rejected per-byte at expert granularity (H4: median 0.43x
  of q4-per-byte) — any correction must be cheaper per byte than a bit-width upgrade,
  which rules out dense fp16 low-rank patches at rank ≥16 per expert.
- imatrix weighting already captures most activation-aware PTQ gain (H6) — QAT must
  beat the imatrix baseline, not the naive baseline.
- Budget context: strict SSD gate needs expert traffic ≪1 MB/token; width-k320 + q3
  is the current best-quality frontier point.

## Proposed pilot: output-side affine correction on packed experts (rank-0/diagonal class)

Per expert e, per output channel o of the down-projection: learn scale a[e,o] and
shift b[e,o] (fp16, 2×2048 params per expert ≈ 8 KiB/expert ≈ 2% of q3 expert bytes)
minimizing teacher-logit KL of the full model on training-split documents, with the
correction folded into the existing dequant affine structure at runtime (zero extra
kernel cost — merged into the scale/zero of the output affine or into the shared-expert
path correction term).

Why this class:
1. It corrects the *systematic* component of quantization error (per-channel bias/gain),
   which activation-aware rounding cannot fully remove because rounding error is
   input-dependent while channel statistics are stable.
2. Exact byte cost is tiny and fully counted: 8 KiB/expert/layer.
3. Zero runtime compute overhead after folding (unlike low-rank patches).
4. Trainable in hours on one T4: freeze everything else, backprop through dequantized
   weights (straight-through not needed — correction is continuous), loss = KL(student‖teacher)
   on val-train split logits, ~2-4k tokens batches.

## Measurement protocol (same discipline as H8)

- train on train split only, select on validation, test untouched.
- primary: paired validation KLD/PPL vs BF16 teacher, compared against (a) uncompressed
  packed baseline without correction, (b) imatrix-only packed baseline — the correction
  must beat (b), not (a).
- secondary: local mixture rel error on heldout rows.
- controls: random-init correction trained with same budget (optimization-noise control);
  correction trained on wrong documents (data-leak control).
- byte ledger: correction bytes added to package AND active traffic (they are read per
  expert-load — same traffic class as the expert itself).

## Escalation path if pilot positive

Extend correction class to per-input-group diagonal (still foldable), then to rare-expert
full-rank correction for the highest-frequency 8 experts only. Each step gated on
byte-normalized benefit vs the q4 upgrade alternative.

## Explicitly out of scope for pilot

Full-network QAT, weight-grid retraining, knowledge distillation of the whole model,
any scheme requiring new kernel types in the runtime.
