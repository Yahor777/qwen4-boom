# Phase 6: hardware co-design, exact execution and bottleneck elimination

Branch: `devin/phase6-hardware-codesign`  
Primary artifact inputs: PR #16 global allocation, PR #17 measured layer-10 QMoE rate, PR #18 expert residual codes, PR #19 Scalar1+rank16 PLE compensation.

## Evidence labels

- **MEASURED**: artifact/header/source measurement or local compile validation on this VM.
- **PROJECTED**: exact arithmetic scaling from a measured component.
- **ANALYTICAL**: schedule/bound calculated from architecture constants and explicit hardware assumptions.
- **BLOCKED**: target-hardware measurement requiring Ryzen 5 5600 + RX570; this VM has no GPU/Vulkan device.

No number in this document is an RX570 measurement. `LOCAL_BENCHMARK.ps1` and the microbenchmarks are the target measurement harness.

## 1. Rechecked global byte budget

The candidate uses:

- QMoE main routed experts projected from measured layer-10 rate **0.9074294368426005 bits/param**;
- Unsloth non-expert allocation;
- Scalar1 + rank16 PLE compensation;
- MTP and vision accounted explicitly;
- GGUF/tokenizer/container metadata allocation **11,006,560 bytes**.

| Configuration | Total bytes | Margin to 10 GB | Quality evidence |
|---|---:|---:|---|
| MTP text-only | 8,887,313,360 | +1,112,686,640 | **NONE for this combination** |
| MTP multimodal | 9,790,135,504 | +209,864,496 | **NONE for this combination** |
| no-MTP text-only | 8,400,521,168 | +1,599,478,832 | **NONE for this combination** |
| no-MTP multimodal | 9,303,343,312 | +696,656,688 | **NONE for this combination** |

Arithmetic storage feasibility is therefore possible even for multimodal+MTP, but only with a **209.86 MB** margin. This is not evidence of quality preservation: PR #17 measured sub-1-bit storage but catastrophic routed quality; PR #19 has only weak local compensation evidence and no end-to-end KLD/PPL.

Exact generated data: `GLOBAL_BUDGET.csv`.

## 2. Execution schedule, not isolated bandwidth ceilings

`LATENCY_MODEL.json` decomposes a verification/decode step into five optimistic components:

1. dense GPU weight traffic or dense compute;
2. CPU expert weight traffic or expert compute;
3. Gated DeltaNet recurrent state read/write;
4. QSA indexer scan plus selected KV traffic;
5. MTP draft weight traffic.

The **serialized estimate** sums optimistic component times and is useful for bottleneck decomposition. The **ideal-overlap envelope** takes their maximum and is not a prediction: dependencies, synchronization, kernel launch overhead and imperfect overlap can make real execution slower than both.

Assumptions are deliberately conservative sensitivity values, not measurements: RX570 effective memory bandwidth 145.6 GB/s, effective FP32 2.55 TFLOP/s, Ryzen 5600 effective DRAM 20.8 GB/s, effective FP32 336 GFLOP/s, PCIe 10.24 GB/s. Expert compute is charged as dense FP32-equivalent MAC work; a fused integer/ternary kernel could change that term while preserving the same mathematical values, but entropy/bit decode overhead can also make it worse. This is exactly why target microbenchmarks are required.

### Short context, 8,192 tokens

| Schedule | Serialized accepted tok/s | Ideal-overlap envelope | Dominant bottleneck |
|---|---:|---:|---|
| normal, batch 1 | 55.24 | 92.77 | dense GPU weights, 10.779 ms |
| MTP batch 3, assumed 1.35 accepted | 37.54 | 75.10 | CPU experts, 17.976 ms; dense GPU weights, 10.779 ms |

Traffic per MTP batch-3 verification step at 8K:

| Component | MB/step |
|---|---:|
| dense weights | 1,569.461 |
| random-unique expert weights | 331.950 |
| GDN recurrent state R/W, external once per step | 125.829 |
| MTP draft indexer+KV | 13.644 |
| MTP catch-up indexer+KV | 15.222 |
| MTP catch-up weights, no lm_head | 74.961 |
| MTP draft weights incl. lm_head reuse | 668.056 |
| indexer scan incl. F32 materialization | 26.214 |
| selected KV | 126.013 |

Important result: even under an **ideal overlap** model and an unproven 1.35 accepted-token assumption, MTP batch 3 does not reach 100 accepted tok/s. Speculation is not a free order-of-magnitude optimization because draft execution reads the MTP layer and lm_head and because verification multiplies expert/state traffic.

### 128K context

| Schedule | Serialized accepted tok/s | Ideal-overlap envelope | Attention/indexer time |
|---|---:|---:|---:|
| normal | 48.07 | 92.77 | 3.169 ms |
| MTP batch 3 | 34.20 | 75.10 | 3.746 ms target + 0.634 ms draft + 0.375 ms catch-up |

At 128K the indexer scan is visible but still not dominant when cache is in VRAM. However the f16 KV+indexer cache with MTP is **3,690,987,520 bytes**, which already exceeds the strict 2 GiB RAM budget by itself.

### 1M context, cache forced over PCIe

| Schedule | Serialized accepted tok/s | Ideal-overlap envelope | Attention/indexer time |
|---|---:|---:|---:|
| normal | 2.86 | 3.01 | 331.779 ms |
| MTP batch 3 | 2.84 | 3.97 | 339.983 ms target + 66.356 ms draft + 33.998 ms catch-up |

The f16 attention KV+indexer cache with MTP at 1M is **29,527,900,160 bytes**. That exceeds the target machine's 24 GiB RAM before model weights, so long context forces offload, compression that changes math, smaller cache dtype, or a reduced context target. None of these is a lossless free win.

## 3. Exact acceleration versus approximation

This project must distinguish three classes:

1. **Bit-exact implementation**: same operations, same finite-precision ordering; output bits unchanged.
2. **Algebraically equivalent in exact real arithmetic**: same mathematical function, but finite-precision reduction order or kernel implementation may change rounding. This is usually acceptable only after numerical/logit validation; it must not be called bit-lossless automatically.
3. **Approximation**: changes logits, probabilities, routing, attention support, cache values or sampling distribution. This cannot be called lossless.

| Method | Exactness status | Potential benefit | Phase 6 verdict |
|---|---|---|---|
| fused quantized matvec | Can be algebraically equivalent if dequantization mapping is exact; bit-exactness depends on arithmetic order | avoids unpack-to-BF16 memory expansion; required for sub-2-bit experts to be useful | **promising but unimplemented for QMoE/Vulkan** |
| CPU/GPU pipelining | Exact scheduling if dependencies are respected | overlaps independent dense/expert/state work | limited by autoregressive/layer dependencies; must be measured |
| asynchronous expert prefetch | Exact only if every actually selected expert is available before use; prediction fallback must be exact | hides memory/SSD latency, not FLOPs | useful for storage-backed experts; cannot remove RAM bandwidth or decode cost |
| speculative verification with dense weight reuse | Lossless only if target verification/rejection sampling is correct | dense weights read once per batch instead of once per token | insufficient: draft cost and expert/state traffic dominate in the schedule |
| exact hierarchical vocabulary projection | Exact for greedy argmax only if certified upper bounds safely eliminate rows; exact softmax needs normalizer mass | may skip lm_head rows | unproven; approximate vocabulary pruning is not lossless |
| fused GDN/hyper-connection ops | Algebraically exact fusion possible; bit-exactness not automatic | reduces intermediate activation traffic | cannot remove the recurrent state lower bound |
| frequency-cached exact PLE rows | Exact if cached bytes/rows are identical and lookup correctness preserved | avoids random page/SSD latency | promising systems optimization, not model compression |
| approximate vocabulary pruning/top-k logits | Approximation | reduces lm_head work | **not lossless** |
| KV/indexer quantization or eviction | Usually approximation unless codec is truly lossless | reduces memory/cache traffic | not acceptable as exact acceleration without validation |

## 4. Concrete bottleneck elimination opportunities

### 4.1 Fused quantized matvec

The projected QMoE main-expert artifact is **3,653,793,520 bytes**, versus **64,424,509,440 bytes** BF16. If runtime decompresses experts to BF16 before matvec, the memory advantage disappears. Therefore fused decode+matvec is a necessary condition for the sub-10GB configuration to have any execution benefit.

Required implementation properties:

- decode entropy/dictionary symbols directly into the multiply path;
- never materialize full BF16 expert tensors;
- preserve scales/zero points and exact value mapping;
- batch verification positions so each unique expert is decoded/read once per step;
- measure unpack FLOPs separately from matrix FLOPs.

The included `qmoe_packet_cpu.cpp` is only a **fixed-2-bit ternary lower-bound proxy**, not the official QMoE codec. It is intentionally small so the target machine can measure whether even a simplified packed format is memory- or decode-bound.

### 4.2 CPU/GPU pipelining and dependency scheduling

A naive schedule already overlaps poorly because of data dependencies:

- router probabilities depend on the current layer hidden state;
- selected expert inputs depend on router output;
- later layers depend on expert outputs;
- draft tokens depend on prior target outputs.

Safe overlap opportunities:

- compute dense shared operations on GPU while CPU executes already-routed experts for the same layer/batch;
- overlap independent hyper-connection mixing and expert compute where the DAG permits;
- prefetch exactly routable experts for the next microbatch only after router probabilities are known;
- use separate CUDA/Vulkan/CPU queues only with explicit event dependencies.

The ideal-overlap envelope in `LATENCY_MODEL.json` is an upper bound, not a plan. At 8K normal decoding it is only **92.77 tok/s** under the sensitivity assumptions even before synchronization overhead, so scheduling alone is not sufficient evidence for 100 tok/s.

### 4.3 Asynchronous expert prefetch

Prefetch is exact only when correctness does not depend on prediction. Two safe designs:

1. predict a superset and fall back to synchronous load for misses;
2. wait for exact router output, then asynchronously load all selected experts while doing independent work.

It cannot help when the bottleneck is sustained DRAM bandwidth or CPU decode FLOPs. At batch 3 the analytical random-unique expert traffic is already **331.95 MB/step**, so prefetch hides latency but not bandwidth/compute.

### 4.4 Speculative verification with weight reuse

Dense weights are reused across verification positions: batch 3 still reads the dense core once rather than three times. This is a real exact batching benefit.

But the Phase 6 architecture model shows the cost:

- total MTP allocation: **486,792,192 bytes**, of which routed experts are **452,984,832 bytes** and other MTP tensors are **33,807,360 bytes**;
- active top-8 routed expert traffic per draft token in the model: **14,155,776 bytes**;
- lm_head/output projection: **286,064,640 bytes**;
- one draft step therefore reads **334,027,776 bytes** and two draft steps in batch 3 read **668,055,552 bytes/step** in the model;
- the draft-cache catch-up hook additionally decodes the accepted verification batch through the draft layer. For batch 3 the model charges **74.961 MB** of catch-up weights (excluding lm_head because catch-up inputs are not output positions) plus **15.222 MB** of catch-up attention/indexer traffic at 8K.

MTP is not automatically a win. The benchmark must report `draft_n`, `draft_n_accepted`, prefill/decode/accepted tok/s and token correctness separately. A greedy token-equality check is a correctness smoke test, not proof of exact distributional equivalence for sampling.

### 4.5 Exact hierarchical vocabulary projection

lm_head is read on every token and again in draft steps. Exact row elimination is possible for greedy decoding only if a certified upper bound proves a row cannot win. Methods include row-norm/Cauchy-Schwarz screening, clustered centroid bounds, or branch-and-bound over row blocks.

Limits:

- Cauchy-Schwarz bounds are often loose;
- exact softmax requires the normalizer over all vocabulary rows; skipping rows changes probabilities unless omitted mass is exactly representable/zero, which floating-point logits generally do not guarantee;
- speculative verification needs probabilities, not just argmax;
- irregular row skipping can destroy coalescing and page locality.

Approximate vocabulary pruning/top-k logits is explicitly **not lossless** and is excluded as an exact acceleration claim.

### 4.6 Fused Gated DeltaNet and hyper-connections

Normal single-token decoding has a recurrent-state external memory lower bound of **125,829,120 bytes/token** read+write across 30 GDN layers. In batched verification the pinned ggml graph receives one state per sequence/layer and copies back one final state, so the schedule charges **125,829,120 bytes once per verification step** as optimistic external-memory traffic; rollback/replay can add acceptance-dependent traffic. Fusing surrounding operations can remove intermediate activation traffic, but not committed state traffic.

Useful exact work:

- fuse scaling/gating/decay with state update;
- avoid separate hyper-connection temporary tensors;
- keep state in device-local memory when the layer is GPU-resident;
- batch verification positions carefully without changing recurrence semantics.

Fusion must be validated numerically because reduction/order changes are not automatically bit-exact.

### 4.7 QSA indexer and KV traffic

The indexer scans compressed/pooled keys after `ggml_get_rows` materializes them into F32. At 1M context the analytical indexer traffic alone is **3,355.443 MB** per token tile across main attention layers: F16 cache read plus F32 gather write plus F32 scan read. The pinned Vulkan lightning-indexer kernel stages each key tile once for up to eight query tokens, so batch-3 verification is charged one such scan rather than three; the two sequential MTP draft steps add **671.089 MB** of draft indexer traffic. Selected KV/compaction traffic remains implementation-dependent and is modeled optimistically.

This is the dominant long-context bottleneck. The most concrete exact optimization found in Phase 6 is a **fused pooled-key indexer kernel**: read the F16 pooled slots directly in the lightning-indexer shader instead of `get_rows -> F32 buffer -> scan`. Because the source cache values are already F16 and the current Vulkan shader converts the gathered F32 values back to F16, this can preserve the same input values while eliminating the F32 gather write and separate F32 scan read. The modeled pooled-key traffic falls from **1,280 bytes/key** to **256 bytes/key** (5x), or at 1M from **3,355.443 MB** to **671.089 MB** per token tile across main attention layers. It must still be validated bitwise because layout, rounding and kernel scheduling can change. Additional exact options are better memory layout, cache residency and mathematically certified screening. Evicting, quantizing or approximating indexer keys changes retrieval/attention unless proven exact.

### 4.8 PLE lookup storage

PLE logical lookup is small (**288 bytes/token** in the current model), but random lazy-mmap access can amplify this to **65,536 bytes/token** in 4 KiB pages. Latency, not bandwidth, is the issue. Exact frequency-aware caching of hot rows is safe if row contents and lookup mapping remain identical. Lossy row reconstruction/pruning is not exact.

## 5. Vulkan/Polaris format support audit

Pinned inspected llama.cpp revision: `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`.

Source findings:

- Vulkan shader generation lists `Q1_0` among non-LUT quant types (`ggml-vulkan.cpp`).
- LUT types include `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`.
- The AMD GCN large-tile path is RADV-only. Its enabled types include `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `Q5_K`, `Q6_K`; `Q1_0` is not in that large-tile list.
- The Vulkan lightning-indexer shader explicitly tiles eight query tokens against each staged key tile (`BT=8`), so verification batching can reuse indexer-key traffic exactly without changing math. However the model graph first uses `ggml_get_rows`, which materializes pooled keys as F32; the execution model therefore charges F16 cache read + F32 gather write + F32 scan read.
- The Vulkan flash-attention implementation has a sparse-compaction path that uses the `n_kv_max` hint and gathers selected positions, but it is conditional on backend tuning, mask properties, KV type, size ratios and row layout. Whether RX570/gfx803 selects it must be measured; it cannot be assumed.
- Compile-time shader availability is not proof of RX570 runtime support or performance. Polaris/gfx803 kernel selection, subgroup behavior, driver differences and memory tiling require target measurement.

Therefore the Phase 6 Vulkan conclusion is **BLOCKED for target performance**. The included Vulkan microbenchmark compiles on this VM, but cannot run here because no Vulkan device/driver is attached.

## 6. Microbenchmarks

Sources: `experiments/phase6/hardware_codesign/microbenchmarks/`.

| Benchmark | What it measures | What it does not measure |
|---|---|---|
| `cpu_memory_avx2` | streaming memory bandwidth, AVX2/FMA throughput, random 4 KiB touches | RX570 Vulkan performance |
| `qmoe_packet_cpu` | fixed-2-bit packed ternary decode+matvec lower-bound proxy | official QMoE entropy codec or model quality |
| `vulkan_stream` + `stream_read.comp` | device-local Vulkan streaming read bandwidth | quantized matvec, MoE routing, end-to-end tok/s |

Validation on this VM:

- GLSL shader compiled successfully with `glslangValidator`;
- all three C++ targets compile;
- Vulkan execution returned target measurement **BLOCKED** because no Vulkan device exists on the VM.

Target build example:

```powershell
cmake -S experiments/phase6/hardware_codesign/microbenchmarks -B build-phase6-micro -DCMAKE_BUILD_TYPE=Release
cmake --build build-phase6-micro --config Release --parallel
.\build-phase6-micro\Release\cpu_memory_avx2.exe 512 6
.\build-phase6-micro\Release\qmoe_packet_cpu.exe 256 3145728 6
.\build-phase6-micro\Release\vulkan_stream.exe 256 10 .\build-phase6-micro\stream_read.spv
```

## 7. Required target measurements

`LOCAL_BENCHMARK.ps1` now implements:

- pinned llama.cpp revision `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`;
- pinned HF revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`;
- SHA256 and size verification for all required GGUF shards;
- no automatic large download unless `-AllowModelDownload` is explicit;
- Vulkan backend and expected device-pattern confirmation from server logs;
- exact token-array filled contexts, not just allocated `n_ctx`;
- cold versus warm cache runs;
- separate baseline and MTP server processes;
- prefill/decode/accepted tok/s;
- draft acceptance counts and ratio;
- MTP versus baseline token/content correctness comparison;
- process peak RAM and best-effort per-process GPU dedicated memory;
- raw response JSON, server logs and machine metadata.

Target-hardware measurement remains **BLOCKED** until run on the RX570 machine.
