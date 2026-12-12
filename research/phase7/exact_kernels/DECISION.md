# Phase 7 decision: exact quantized execution and hardware measurement

## Verdict

**NO-GO for the current exact QMoE CPU execution path as a route to 100 accepted tok/s.**

**INCONCLUSIVE but technically promising for further exact kernel research:** the asymmetric ternary transformation is real, the fused compressed implementation is numerically consistent, and AVX2 gives a large kernel-level speedup, but the measured VM implementation remains orders of magnitude away from the required full-model expert throughput.

**BLOCKED for RX570/Vulkan execution:** this VM has no GPU/Vulkan device. No RX570 measurement is claimed.

## What was newly implemented and measured

Implemented in `experiments/phase7/exact_kernels/qmoe_kernel_benchmark.cpp`:

1. `qmoe_dense_dequant_matvec` — decode QMoE dictionary payload to a dense row and run FP32 matvec.
2. `qmoe_dict_fused_scalar` — variable-length dictionary decode plus direct asymmetric ternary accumulation without materializing the matrix.
3. `ternary_direct_scalar` — fixed 2-bit ternary control format plus direct accumulation.
4. `ternary_direct_avx2` — AVX2 fixed 2-bit control kernel.
5. `qmoe_rowdecode_avx2` — QMoE dictionary row decode into one cache-resident row plus AVX2 accumulation; never materializes the full matrix.

Measured matrix: `512x2048`; each table entry is the median of three independent benchmark-process medians. Synthetic control with PR #17 zero fraction `0.8752225575347742`, not real extracted Qwen weights. Full data: `KERNEL_BENCHMARK.csv`. The synthetic compressed payload is about **0.776 bits/param** before row/shared overhead and **0.828 bits/param** including the benchmark amortized overhead, below the PR #17 measured total rate **0.907429 bits/param**; therefore this control may understate real dictionary decode work and must not be treated as real-weight performance. The packed dictionary entry embeds its length in bits 56..59 of one 64-bit word, matching the 8-byte static dictionary budget rather than a padded in-memory struct.

Warm 6-thread medians on the VM:

| kernel | batch 1 | batch 8 | input physical bytes |
|---|---:|---:|---:|
| QMoE dense dequant + matvec | 0.801 ms | 1.016 ms | 108,526 |
| QMoE dictionary fused scalar | 0.595 ms | 0.721 ms | 108,526 |
| fixed2 direct scalar | 0.405 ms | 0.437 ms | 266,240 |
| fixed2 direct AVX2 | 0.150 ms | 0.467 ms | 266,240 |
| QMoE rowdecode AVX2 | 0.185 ms | 0.524 ms | 108,526 |

Interpretation:

- Against dense dequant + matvec, QMoE scalar fusion is only about **1.35x** faster at batch 1 and **1.41x** at batch 8.
- QMoE rowdecode AVX2 is about **4.33x** faster than dense dequant at batch 1 and **1.94x** at batch 8.
- Fixed2 AVX2 is faster than QMoE rowdecode AVX2 at batch 1 (**0.150 vs 0.185 ms**), showing that dictionary decode still costs performance even though it reduces physical bytes from **266,240 to 108,526**.
- These are kernel medians on a shared VM; cold-cache rows are noisy and batch-8 timings vary substantially across repeated full runs. They must not be treated as target-hardware truth.

Numerical results:

- maximum reported relative L2 in the benchmark is below **5e-7** against an FP64 reference.
- QMoE dictionary and fixed2 direct variants produce the same quantized mathematical values.
- FP32 accumulation order still causes normal floating-point roundoff; the exactness claim is algebraic, not bitwise FP32 identity.

## Measured kernel scaling consequences

`RUNTIME_COMPONENTS.json` substitutes the measured `qmoe_rowdecode_avx2` time into the PR20 expert-count model.

Using the warm 6-thread batch-1 median `0.000184876 s` per representative projection:

| projection screen | projected expert-kernel time | kernel-only token view |
|---|---:|---:|
| normal batch1 main routed experts | 0.177481 s/token | **5.63 tok/s** |
| MTP batch3 unique main experts, PR20 GPU-resident MTP layer | 0.515977 s/step | **2.62 accepted tok/s** at assumed 1.35 accepted |
| MTP batch3 pessimistic CPU placement for draft/catch-up experts | 0.537751 s/step | **2.51 accepted tok/s** at assumed 1.35 accepted |

These first numbers are **kernel-only bottleneck screens**, not full-model predictions. The PR20 substitution uses the GPU-resident MTP-layer layout; the CPU-placement row is only a sensitivity. `RUNTIME_COMPONENTS.json` also substitutes the measured CPU kernel into the full PR20 schedule while leaving dense GPU execution, KV/indexer traffic, GDN state, MTP draft/catch-up weights, PCIe and acceptance assumptions analytical:

| PR20 scenario after CPU substitution | serialized accepted tok/s | ideal-overlap envelope |
|---|---:|---:|
| 8K normal batch1, no cache PCIe | 5.27 | 5.63 |
| 8K MTP batch3, assumed 1.35 accepted, no cache PCIe | 2.53 | 2.62 |
| 8K MTP batch3, cache over PCIe | 2.45 | 2.62 |
| 1M normal batch1, cache over PCIe | 1.92 | 3.01 |
| 1M MTP batch3, assumed 1.35 accepted, cache over PCIe | 1.39 | 2.62 |

These are not RX570 measurements. They are VM-measured CPU kernels plus PR20 analytical bandwidth/cache terms. Nevertheless they show that the current exact QMoE kernel implementation is not close to the required throughput: even perfect overlap cannot turn this kernel bottleneck into 100 tok/s.

The key reason is arithmetic volume: normal decoding touches 8 experts x 40 layers x 3 projections = **960 expert projections/token**. Sparse random routing means batch-3 verification has little expert reuse: mean multiplicity is near one under the PR20 random-control model. A compressed format alone does not remove instruction/decoding cost.

## Exactness of the user's asymmetric ternary transformation

The transformation

```text
dot(w,x) = a*sum(x[j] where w[j]=a) + b*sum(x[j] where w[j]=b)
```

is algebraically correct for a row containing only `{a,0,b}`. The benchmark confirms that direct accumulation and dense dequant represent the same quantized values within FP32 roundoff. This transformation eliminates multiplies, but does **not** automatically eliminate:

- compressed-symbol decode work;
- weight stream scanning;
- activation loads;
- horizontal reductions;
- thread synchronization;
- memory bandwidth.

Therefore it is a necessary exact kernel direction, not proof of a 100 tok/s execution path.

## llama-modchip review

Repository inspected: `synchopate/llama-modchip` at `8fbf10c783699453d17b71318299856e9ada819c`.

Relevant findings:

1. **AVX2 is present, not only AVX-512.** The project explicitly ships AVX2 portable binaries and documents AVX2 batched `1x2/1x3/1x4/1x8` quantized dot kernels with claimed `1.19x-4.23x` single-load speedups across several formats. This is relevant to Ryzen 5600. However the strongest published end-to-end numbers are measured on much stronger systems, especially Ryzen 9 9955HX/Zen 5, not Ryzen 5 5600.
2. **RouteCrack 2.0** is a predictive/speculative system. Its heuristics, tables, arbiter and draft length control affect speed/acceptance, not correctness under exact verification. However modchip's own documentation reports divergence on high-entropy workloads at near-tied logits because batched verification changes FP32 accumulation order versus `N=1` GEMV. Thus it is real-valued target-verified but not generally bitwise exact unless deterministic/order-preserving kernels are proven.
3. **SealKV** is explicitly low-bit KV cache compression (`k4v4/k4v2/k2v2`). Even when NIAH/PPL results are good, it is **lossy approximation**, not mathematically lossless execution. It cannot be counted as exact acceleration.
4. **`--sf1bit-lmhead mtp`** can be strict for target logits because the approximation is confined to the draft side. **`both`** is explicitly a top-256 shortlist approximation and is not full-vocabulary lossless.
5. **Upstream QSA bypass** is claimed bit-exact in modchip documentation across a threshold and is potentially relevant, but requires independent source-level and target-hardware validation.
6. **`--mtp-vocab-trim`** restricts draft vocabulary and is not exact for unrestricted model behavior; it may be safe only if confined to proposals and full target verification remains exact.
7. AVX-512-only kernel results must not be transferred to Ryzen 5600. Ryzen 5600 supports AVX2/FMA, not AVX-512.

## TernaryNet runtime review

Repository inspected: `TernaryNet/llama.cpp` at `036fa842fe7f9c04c4fae99b5bce8cfa0c3beb24`, especially `docs/inkling2.md`.

Relevant findings:

1. It adds dense low-bit formats `T3_0/T3_1`, `P5_0/P5_1`, `U9_0/U9_1` plus CPU, CUDA and Metal kernels.
2. The measured speed table is GPU/Metal-centric: RTX PRO 6000, H100, L40S and Apple M2 Pro. It does not provide Ryzen 5600 AVX2 evidence.
3. In the inspected x86 CPU source, `ggml_vec_dot_t3_0_q8_0` and `ggml_vec_dot_t3_1_q8_0_generic` are scalar decode/multiply-add loops; no specialized x86 AVX2 T3 kernel was found. Thus TernaryNet does not currently provide a transferable AVX2 exact acceleration proof for Ryzen 5600.
4. Draft-head verification can change outputs near ties because batching changes floating-point operation order, as its own documentation warns. This is not bitwise exact execution even when the real-valued mathematical function is intended to be the same.
5. T3 quantization is itself lossy relative to the original BF16 model. Even perfect ternary kernels do not solve Qwen4 quality preservation.

## Fused F16 indexer correctness

Reference tests in `FUSED_INDEXER_TESTS.json` pass:

- exhaustive finite-value `F16 -> F32 -> F16` bitwise roundtrip: PASS;
- identity between sort-based and independent iterative deterministic top-k implementations for random baseline, exact ties, near-equal half-ulp inputs, `-inf` masks and boundary sizes: PASS;
- 7 cases total.

This supports the exactness of removing the F32 gather **only if** the direct implementation preserves layout, finite values, mask semantics, deterministic tie behavior and F16 arithmetic. It is not Vulkan execution evidence.

The user's traffic correction is correct: `1280 -> 256 bytes/key` is a 5x reduction of that one traffic component, not a 5x model speedup. At the PR20 sensitive bandwidth `145.6 GB/s`, the saving is approximately 0.144 ms at 8K, 2.305 ms at 128K and 18.437 ms at 1M per indexer token tile across main attention layers.

## Cache/memory budget

`CACHE_BUDGET.csv` uses complete projected MTP multimodal model residency `9,790,135,504` bytes plus cache/state. Placement rows are theoretical byte-capacity upper bounds and reserve no memory for OS, runtime, allocator fragmentation, page tables or inference workspaces.

Important rows:

| context/profile | host bytes | GPU bytes | disk spill bytes |
|---|---:|---:|---:|
| 8K target f16 | 1,493,806,288 | 8,589,934,592 | 0 |
| 8K strict f16 | 2,147,483,648 | 3,221,225,472 | 4,715,031,760 |
| 128K target f16 | 4,954,107,088 | 8,589,934,592 | 0 |
| 128K strict f16 | 2,147,483,648 | 3,221,225,472 | 8,175,332,560 |
| 1M target f16 | 25,769,803,776 | 8,589,934,592 | 5,021,215,952 |
| 1M strict f16 | 2,147,483,648 | 3,221,225,472 | 34,012,245,200 |

Strict profile remains impossible without lossy cache compression, reduced context, or disk streaming. Even target 1M exceeds usable residency once the complete model is included.

Strict compute/storage bottleneck screens are also far below the target: the warm 2-thread VM kernel scales to only **1.73 tok/s** expert-kernel-only before all other components, and strict 100 MB/s SSD cold-streaming of the top-8 expert bytes alone would take **1.142 s/token** (**0.876 tok/s**) before compute; this is a no-reuse streaming sensitivity, not an absolute cached-system ceiling. These are not strict-hardware measurements, but they are bottleneck screens, not proof of feasibility.

`q8_0_approx` and `q4_0_approx` rows are included only as capacity sensitivities. They are not lossless and are not a quality-preserving solution.

## Remaining hypotheses worth testing

1. **Bit-parallel AVX2 ternary kernels:** process 32/64 packed trits per step using bitmask expansion and integer SIMD, without row decode. Required improvement is large; current AVX2 rowdecode is not enough.
2. **Routing-aware expert batching:** real routed assignments may be correlated across verification positions. Measure actual expert multiplicity rather than random controls before concluding batching is useless.
3. **Direct F16 indexer kernel:** exactness is plausible and now reference-tested, but RX570 implementation/measurement remains blocked.
4. **AVX2 batched quantized dot products from llama-modchip:** relevant as implementation evidence, but must be independently benchmarked on Ryzen 5600 and integrated with the actual QMoE bitstream.
5. **Draft-only vocabulary screening:** potentially exact for target outputs if used only for proposals and full target verification is unchanged. Target-side top-k logits pruning is not lossless.

## Final answer

The exact ternary algebra is valid and implementable. The best new compressed CPU kernel (`qmoe_rowdecode_avx2`) is measurably faster than dense dequant, but the projected expert-kernel-only throughput is only about **5.63 tok/s** normal or **2.62 accepted tok/s** in the PR20 MTP screen on this VM before all other model components. Therefore the current exact QMoE execution path is **NO-GO** for 100 accepted tok/s. A fundamentally better bit-parallel AVX2 kernel and real routing-aware batching evidence are required before the question can be reconsidered.
