# Phase 6 decision: hardware co-design and exact execution

Branch: `devin/phase6-hardware-codesign`

## Decision

**NO-GO for a claimed ≥100 accepted tok/s target configuration.**

**INCONCLUSIVE but promising for exact execution co-design as a bottleneck-reduction program.**

**INCONCLUSIVE/NO-GO for model quality** because the arithmetic sub-10GB combination has no end-to-end quality evidence.

**BLOCKED for RX570/Vulkan measurement** because this VM has no GPU/Vulkan device. The target harness and microbenchmarks are prepared.

## Quantitative basis

### Storage

The rechecked byte budget is:

| Configuration | Total bytes | Margin to 10 GB |
|---|---:|---:|
| MTP text-only | 8,887,313,360 | +1,112,686,640 |
| MTP multimodal | 9,790,135,504 | +209,864,496 |
| no-MTP text-only | 8,400,521,168 | +1,599,478,832 |
| no-MTP multimodal | 9,303,343,312 | +696,656,688 |

This uses PROJECTED QMoE main-expert storage from the measured layer-10 rate, measured Unsloth non-expert allocation, Scalar1+rank16 PLE bytes, explicit MTP/vision and metadata. It must not be interpreted as quality preservation.

### Execution schedule

At 8K context under the explicit sensitivity schedule:

| Schedule | Serialized accepted tok/s | Ideal-overlap envelope |
|---|---:|---:|
| normal batch 1 | 55.24 | 92.77 |
| MTP batch 3, assumed 1.35 accepted | 38.19 | 75.10 |

The ideal-overlap envelope is not a prediction. Even that optimistic envelope remains below 100 accepted tok/s for the MTP case because CPU expert work dominates and MTP draft weight traffic remains substantial. Expert compute is charged as dense FP32-equivalent work; fused integer/ternary execution may change that term, but decode overhead may also worsen it. Exact scheduling alone is therefore insufficient evidence for the target.

At 1M context with cache over PCIe:

| Schedule | Serialized accepted tok/s | Ideal-overlap envelope |
|---|---:|---:|
| normal batch 1 | 2.86 | 3.01 |
| MTP batch 3 | 3.06 | 3.97 |

Long-context memory is an independent hard blocker:

- 128K f16 KV+indexer cache with MTP: **3,690,987,520 bytes**, already above strict 2 GiB RAM;
- 1M f16 KV+indexer cache with MTP: **29,527,900,160 bytes**, above the target machine's 24 GiB RAM before model weights.

## Exact methods worth continuing

1. **Fused quantized expert matvec** — necessary to prevent compressed experts from being unpacked back into large memory traffic. Must be implemented for the actual QMoE/quant format and validated numerically.
2. **Dependency-aware CPU/GPU pipelining** — exact scheduling can reduce idle time, but cannot remove weight traffic or FLOPs; needs target measurements.
3. **Exact expert batching/prefetch with fallback** — batching verification positions reuses dense weights and unique experts, but speculative draft cost can exceed the benefit.
4. **Fused pooled-key indexer kernel** — direct F16 pooled-slot scan can remove the current F32 gather write+read traffic while preserving input values; requires bitwise validation.
5. **Fused GDN state/hyper-connection kernels** — can remove intermediate traffic, not the 125.8 MB/token recurrent state lower bound.
6. **Exact cache-aware PLE row caching** — frequency caching is safe if exact row contents and lookup mapping are preserved.

## Methods rejected as lossless acceleration claims

- Approximate vocabulary pruning/top-k logits: changes logits/probabilities.
- Unvalidated KV/indexer eviction or quantization: changes attention support/values.
- Lossy PLE reconstruction presented as exact lookup.
- CUDA-derived assumptions about Vulkan/Polaris support or speed.
- The claim that MTP is inherently faster: in the Phase 6 schedule it adds substantial draft weight traffic and multiplies expert/state traffic.

## Vulkan/Polaris conclusion

Compile-time llama.cpp source inspection shows Vulkan shader generation for Q1_0 and IQ1/IQ2 families, but AMD GCN large-tile support is selective and RADV-only. RX570/gfx803 runtime behavior and speed remain **unmeasured/BLOCKED**. No support or performance conclusion is inferred from CUDA implementations.

## What was newly produced

- `EXECUTION_CO_DESIGN.md` — exact/approximate acceleration analysis and bottleneck elimination plan.
- `LATENCY_MODEL.json` — dependency-component schedule, traffic decomposition and memory constraints.
- `GLOBAL_BUDGET.csv` — exact rechecked byte budgets.
- `LOCAL_BENCHMARK.ps1` — pinned persistent-server RX570 benchmark harness with exact filled contexts, cold/warm control, shard hashes, Vulkan confirmation, memory peaks and MTP correctness.
- `experiments/phase6/hardware_codesign/microbenchmarks/` — small CPU/Vulkan microbenchmark sources requiring no model download.
- `experiments/phase6/hardware_codesign/test_phase6_model.py` — exact accounting tests.

Validation performed on this VM:

- generated CSV/JSON match exact accounting tests: **4/4 passed**;
- CPU microbenchmarks compile;
- Vulkan microbenchmark compiles;
- GLSL shader compiles with `glslangValidator`;
- Vulkan target execution is **BLOCKED** because no Vulkan device exists on this VM.

## Final answer to the Phase 6 question

There are concrete exact execution optimizations worth implementing, but they do not yet constitute a physically demonstrated path to **≥100 accepted tok/s**. The dominant exact bottleneck is not a single independent bandwidth ceiling: it is the coupled schedule of dense weight traffic, quantized expert decode/batching, recurrent state updates, MTP draft weights, QSA indexer traffic and synchronization. The first worthwhile engineering milestone is a target-measured fused quantized matvec plus persistent-server baseline/MTP benchmark on RX570; without those measurements any 100 tok/s claim would be unsupported.
