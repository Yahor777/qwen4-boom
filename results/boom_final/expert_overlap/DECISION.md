# DECISION: routed expert overlap bounds MM/MMID verification speedup

## Статус

PASS as a measured diagnostic; negative for the hypothesis that a faster batch-invariant MM/MMID kernel alone can remove most multi-token verification cost. Exact batch-invariant matmul remains necessary for correctness, but the measured compulsory routed-expert byte traffic already explains most scan-time scaling.

## Вопрос

Может ли weight-stationary/multirow batch-invariant MM/MMID kernel amortize batch2/3 verification enough to make exact MTP clearly faster on CPU?

## Method

- Checkpoint: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.
- Diagnostic patch: `runtime/boom_final/patches/llama-cpu-expert-id-trace.patch`, sha256 `03c1268df0c3248ba91d0edd84505b4654264f923cee21e68d2fc085bfa1465f`; default OFF, prints top8 `ffn_moe_argsort` IDs only with `GGML_CPU_TRACE_EXPERT_IDS=1`.
- Harness: `runtime/boom_final/tools/bench_decode_batch.cpp` sha256 `9e6b253ec27e26afd7a6aade3274896471e0ac9a5f268fed910a03fc64250c0f`, fixed 768-token prefill and 8 decode scans. `varied` mode feeds the fixed generated-token sequence shifted by row; `same` mode repeats token 763 and is retained as a sensitivity control.
- Analysis: `runtime/boom_final/tools/analyze_expert_overlap.py` sha256 `44abf6b3f2bcd28d0d55d166afd707e970c650cd94f2ce5ff420d78bb82d4ed9`; raw traces are gzipped in this directory. Instrumented AVX2 server sha256 `9d7ed4defadbc6659b334d868361e8ff8a473ec8ceb1f8dffe0f007336898380`.

## Byte ledger from checkpoint tensors

- routed Q3_K experts, all slots: `13841203200` bytes
- bytes per selected expert per layer: `1351680`
- active MoE layers observed in runtime trace: 39
- batch1 top8 routed bytes per scan: `421724160` bytes (402.19 MiB)
- output head: `349634560` bytes; shared experts total in checkpoint: `86507520` bytes; embedding: `286064640` bytes

## Measured overlap and scan scaling

Varied-token control:

| batch | mean unique experts/layer | unique ratio | routed unique bytes/scan | byte ratio vs B1 | measured scan ratio vs B1 |
|---|---:|---:|---:|---:|---:|
| 1 | 8.000 | 1.000 | 421724160 | 1.000 | 1.000 |
| 2 | 13.013 | 0.813 | 685977600 | 1.627 | 1.652 |
| 3 | 16.500 | 0.688 | 869806080 | 2.063 | 2.216 |

Effective routed-byte rate inferred at scan medians is nearly constant: 6.25/6.15/5.82 GB/s for batch1/2/3. This is not a pure bandwidth benchmark because attention, dense/shared weights, recurrent state and compute are included; the important fact is that scan-time scaling closely tracks unique routed expert bytes.

Same-token sensitivity control is much more optimistic (batch2 unique ratio 0.597, batch3 0.430), so overlap strongly depends on input distribution. The varied-token control is still synthetic and is not claimed to equal real MTP draft distributions.

## Interpretation

The existing rowwise/blocked MM/MMID path already gets whatever reuse is available from shared selected experts. A perfect weight-stationary kernel cannot avoid reading experts that are unique to different verification rows. With varied inputs, batch2 still needs about 81% of the fully independent routed-expert traffic, and batch3 about 69%; measured scan cost scales slightly worse than those compulsory-byte ratios. Therefore kernel optimization can at most remove the residual overhead and decode/compute inefficiency, not the dominant unique expert traffic.

This directly limits exact MTP speedup: higher acceptance reduces the number of target scans, but every wider scan still has a large compulsory byte cost unless expert overlap/sparsity/bytes are improved or draft lengths are chosen adaptively.

## Limitations

- Cloud AVX2/Xeon diagnostic only; no RX570/Vulkan/target-hardware claim.
- Synthetic decode inputs after one fixed prefill, not real reduced-vocab or integrated draft traces.
- Prefill expert traffic excluded.
- Checkpoint contains 40 router tensors, but runtime trace contains layers 0-38; the byte model uses only the 39 active traced MoE layers.
- This diagnoses verification cost; it does not prove a ceiling for every possible kernel implementation.

## Decision

Do not prioritize further generic tiled MM/MMID padding/reuse work as the main speed lever. Use this overlap measurement to drive acceptance economics and expert-byte reduction. If more kernel work is done, first produce operation-level profiling showing a residual beyond compulsory unique expert traffic.
