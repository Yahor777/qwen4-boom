# DECISION: production Vulkan per-op profile fragment

## Статус

Diagnostic only, not target evidence and not a speed claim. `GGML_VK_PERF_LOGGER` forces graph submit/wait, so wall time is inflated and cannot be compared with normal pipeline A/B. The purpose is production-graph per-op attribution, not end-to-end benchmarking.

## Method

Run: same production checkpoint/cache1024/c512/b8/ub8/polarislike controls as the pipeline artifact, prompt `2+2=`, `-n 4`, baseline unpinned expert streaming. A local profiling-only compatibility adjustment allowed the Vulkan perf logger to reuse an already-open compute context because streamed expert/slot-map copies leave copy commands pending; this adjustment is not part of the pipeline patch.

Raw output: `vkperf_n4_baseline.stderr`; parsed rows: `vkperf_n4_analysis.json`.

## Largest measured GPU-kernel groups in the mixed prompt+decode fragment

- MoE expert matmul: `96.364 ms` batched/prefill-like plus `45.391 ms` decode/mixed rows.
- Dense non-ID matmul: `117.023 ms` in `n=1` rows and `98.290 ms` in `n=4` rows.
- Output head alone (`MUL_MAT_VEC q5_K m=248320 n=1 k=2048`): `33.265 ms` across 4 output positions, about `8.316 ms` per output position on this T4 diagnostic.
- GatedDeltaNet recurrent operator: `13.545 ms`; SSM conv `2.989 ms`.
- Elementwise/norm/copy/other mixed rows: `60.638 ms`; SCALE alone `8.423 ms` before the earlier non-default fusion patches.

## Interpretation

Expert disk reads are the dominant streamed-expert critical-path term after corrected pipeline v3 instrumentation, but they are not the whole-model constraint. Even with expert I/O free, output-head/dense matmul and recurrent/nonmatmul work remain large enough to matter for the 10 ms/output owner gate. These rows are cloud T4 synchronized diagnostic values and must not be extrapolated to RX570.

## Limitations

Tiny n4 fragment mixes one prompt boundary with decode; `n=1` output head includes the prompt-boundary logits evaluation. Perf logger serialization changes overlap and wall time. No exactness validation was performed for the profiling-only Vulkan compatibility tweak because it was not a candidate runtime patch.
