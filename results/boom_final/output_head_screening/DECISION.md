# Output-head exact screening feasibility

Status: FAIL_AS_USEFUL_EXACT_SCREENING_PATH / ORACLE_UPPER_BOUND_ONLY

## Hypothesis

The 248320-row q5_K output head might avoid most work by using exact geometric
bounds (`logit <= partial + sum future ||w_i,b|| ||h_b||`) and computing only a
small candidate set exactly. This experiment does not implement a runtime
kernel; it tests whether even an oracle best-logit lower bound would prune
enough work to matter.

## Inputs and validation

Model: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`
(size 18795708096 B, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`).
The q5_K output matrix was dequantized once to float32 shape `(248320,2048)`:
`/home/ubuntu/output_weight_q5k_dequant_f32.npy`, sha256
`cca5308c817ed0f1f03c81b8138fb2c86589cd7fbdcb8e2930233c34a30e5cb9`.

Real final hidden rows were captured for four independent prompts (raw math,
English math, English code, Russian), 8 greedy rows each. Captured hidden rows
were validated by recomputing all logits offline: argmax matched the runtime
argmax in 8/8 rows for every prompt. Maximum absolute max-logit deviation was
0.0397 due numerical reduction-order/dequantized-reference differences, so this
is geometric feasibility evidence, not bitwise runtime semantics.

The public embedding API currently cannot extract qwen4exp final hidden rows:
qwen4exp `res->t_embd` is width 2048 while `n_embd_out()` is 8192, causing an
out-of-bounds tensor copy. Capture used the diagnostic-only patch
`runtime/boom_final/patches/llama-qwen4exp-embd-diagnostic-copy.patch` plus
`llama_get_embeddings()` for a single output row. That patch is explicitly not
a proposed general fix because embedding stride/reorder semantics remain
inconsistent for multi-output use.

Representative command:

```bash
CUDA_VISIBLE_DEVICES=0 /home/ubuntu/boom-speed-artifacts/capture_hidden \
  /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  hostcache '17,10,17,28' 8 > raw_hidden.json
```

Capture binary sha256 `89b785e8fbea53c69f8b57b6c5393c5a01a8d7c49f3bc09bf8c9f9032561c0e2`;
local libllama sha256 `bd3651556ed57fceaeaecd2885a4d7b86be1bfe4efab5abcc04fd647914409d2`.

## Results

Mean fraction of rows left unpruned by simple exact Cauchy bound:

| prompt set | simple row-norm bound | mean-centered bound |
|---|---:|---:|
| raw `2+2=` | 1.00000 | 0.99964 |
| English math | 1.00000 | 0.99923 |
| English code | 1.00000 | 0.99928 |
| Russian | 1.00000 | 0.99958 |

Even with a perfect oracle lower bound equal to the true maximum logit,
progressive block screening still performs most multiplications:

| prompt set | 4 blocks | 8 blocks | 16 blocks |
|---|---:|---:|---:|
| raw `2+2=` | 0.9433 | 0.8469 | 0.8117 |
| English math | 0.8702 | 0.7984 | 0.7600 |
| English code | 0.8562 | 0.7912 | 0.7560 |
| Russian | 0.9658 | 0.8568 | 0.8174 |

These fractions count input-dimension multiplications actually performed under
an optimistic oracle. They do not include bound computation, row selection,
irregular memory access, or fallback exact evaluation. Some rows lose the true
argmax in the progressive diagnostic because float32 partial accumulation order
differs from the full BLAS reduction; that makes the result numerically
non-exact as written, but does not rescue feasibility: exact-preserving padding
or re-evaluation would cost more, not less.

## Interpretation

Hidden-vector norms are large (mean 113.0-137.6 across these prompts), while
mean-centered output-row residual norms remain about 90.8% of original row
norms. Logit margins are small relative to loose high-dimensional Cauchy
bounds. Consequently the exact geometric bound is nearly useless, and even a
perfect oracle progressive version saves only about 18-24% of multiplications
at 16 blocks before implementation overhead.

The measured T4 q5_K output head cost is already only about 2.29 ms at batch1
and 6.62-7.30 ms at batch8 in `results/boom_final/gpu_dense_execution`.
A theoretically perfect 20% saving of one component cannot provide the required
order-of-magnitude end-to-end improvement, especially because dense non-head
and routed expert costs dominate.

## Decision

Do not pursue simple Cauchy/mean-centered/progressive output-row screening as a
speed path. Do not add runtime complexity or enable any such flag. This is a
negative result only; it does not rule out a different verified low-error
sketch/quantized filtering design, but any such design must prove rigorous
error bounds and byte/movement savings separately.

## Files and hashes

Diagnostic patch sha256 `e642bf4f5701efca119153e32d85c8908a95a4bb89eaa9898f9b2afa78a42f6c`.
Script sha256 `b513267b15bff5f51bd8aabe83c6b574c5d7bc13ebd5daac723dbec4cc4a57b1`.
Capture JSON sha256:
raw `bbac65df0226fe1ffa8d93487409b11189027ad33bccabd5efaa24bd94c8db54`,
math `157d3e9d74a998e1e460e7a9375ace8633516361172f147e92eca8efb09eb27c`,
code `5bea349053ca9e61ce621d8685696cee9a1ebbb30a03cf692cbcec7fc0213b47`,
Russian `16a8fb91e1b65f7233cbdf5c859e41c37749f3d7705836be586304b779e7b413`.
Aggregate summary sha256 `5a930b9bc816cf52d33e6f242f5b63eebdf72084d8125c3282d8cd0f33f5fb21`.
Analysis JSON sha256:
raw `fe107d043230b63e41054f1b50693e2ae0748fde587ba14b80a2ef1088535013`,
math `91e45a8426dd27da04853511ee921593e6b7147a4c9a744e200a120de49e1769`,
code `639abbca10751d86680672308662b5d8b6bfba78b382fa64f790b079da6a9ecf`,
Russian `e873191009c89a1e2715105e1d07b9163870176963e770409f14830f68b1a08f`.
