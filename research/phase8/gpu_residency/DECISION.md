# Phase 8 decision: GPU-resident execution and width-adaptive runtime

## Verdict

**NO-GO for the complete target today.** Width reduction plus full GPU expert residency is the first configuration family that comes close to the 100 tok/s execution envelope, but it still does not reach it in the analytical bandwidth-bound model and has **no quality evidence** for the reduced expert width. Width reduction is an approximation/architecture change, not exact execution: preserving capabilities would require distillation/fine-tuning evidence, and no such end-to-end evidence exists.

The central result is not another storage observation. It is an execution-placement result:

| configuration at 8K, batch-3 verification | placement | accepted tok/s, analytical |
|---|---:|---:|
| width96, CPU experts | feasible | 5.42 serialized / 5.83 ideal-overlap |
| width96, full GPU experts | feasible with 512 MiB reserve | 68.45 |
| width112, full GPU experts | feasible with 512 MiB reserve | 66.79 |
| width128, full GPU experts | feasible with 512 MiB reserve | 65.99 |
| width256, partial GPU experts | feasible, 59.8% experts on GPU | 4.31 serialized / 4.63 ideal-overlap |
| width512, partial GPU experts | feasible, 29.9% experts on GPU | 2.24 serialized / 2.32 ideal-overlap |
| width256/512, hypothetical full GPU experts | **not feasible in 8 GiB** | 57.68 / 46.08 if memory limits are ignored |

These are **analytical GPU bandwidth bounds combined with measured VM CPU controls**. They are not RX570 measurements. `SPECULATION_BREAK_EVEN.csv` is a sensitivity surface and does not enforce VRAM capacity: width256/512 full-GPU rows are hypothetical unless placement is feasible.

## Exact width arithmetic

q4_0/iq4_nl-style block accounting uses 18 physical bytes per 32 quantized values: 16 nibble bytes plus one fp16 scale. All expert tensor byte sizes in these layouts are already multiples of 64 bytes, so the model charges zero additional GGUF tensor-offset alignment padding. Width affects the expert matrices asymmetrically:

- gate/up: input dimension remains 2048, so no width padding is needed for quantization blocks;
- down: input dimension is the expert width, so widths not divisible by 32 require padding or zero-fill;
- width112 therefore has physical down width128; width144 has physical down width160 in the custom minimal layout;
- `WIDTH_RUNTIME.csv` reports both logical-width FLOPs and padded-execution FLOPs; the GPU latency model charges padded-execution FLOPs because block kernels must process zero-padded down-input blocks. Padding raises width112 batch1 expert FLOPs from 440,401,920 to 461,373,440 per token and width144 from 566,231,040 to 587,202,560.

Complete totals apply the same reduced width to the MTP routed experts. `WIDTH_RUNTIME.csv` also keeps `original_mtp_*` totals for the conservative case where only the 40 main layers are narrowed. The table below is the **custom minimal width-adaptive layout**, not stock GGUF. It keeps gate/up at logical width while padding only the down-projection input stride. Stock-compatible uniform zero-padding is also reported in `WIDTH_RUNTIME.csv`: width112 becomes physically identical to width128 (`442,368` bytes/expert-layer), and width144 becomes width160 (`552,960` bytes/expert-layer). Thus the width112/144 savings below require format, graph, metadata, and kernel changes; they are not available in unmodified llama.cpp/GGUF.

| width | bytes/expert-layer | main-40-layer expert bytes | text complete bytes | multimodal complete bytes |
|---:|---:|---:|---:|---:|
| 96 | 331,776 | 3,397,386,240 | 8,262,855,904 | 9,165,678,048 |
| 112 | 405,504 | 4,152,360,960 | 9,036,704,992 | 9,939,527,136 |
| 128 | 442,368 | 4,529,848,320 | 9,423,629,536 | 10,326,451,680 |
| 144 | 516,096 | 5,284,823,040 | 10,197,478,624 | 11,100,300,768 |
| 256 | 884,736 | 9,059,696,640 | 14,066,724,064 | 14,969,546,208 |
| 512 | 1,769,472 | 18,119,393,280 | 23,352,913,120 | 24,255,735,264 |

Width96 and width112 are below decimal 10 GB in the current multimodal+PLE accounting only for the custom minimal width-adaptive layout; width112 has just 60,472,864 bytes of margin. Width128 is below 10 GB text-only but exceeds 10 GB once vision is included. This is byte arithmetic only; it does not establish model quality.

## CPU measured controls

The VM CPU benchmark was corrected to the actual q4_0 low/high-nibble layout. Warm 6-thread batch-4 medians for one expert layer, three projections. Batch4 is the nearest measured upper control for batch3 verification; it computes one extra lane and is therefore conservative for routed verification compute:

| width | measured batch4 CPU control time |
|---:|---:|
| 96 | 248.7 us, measured VM control |
| 112 | 347.7 us, measured VM control |
| 128 | 193.3 us, measured VM control |
| 144 | 367.3 us, measured VM control |
| 256 | 780.1 us, measured VM control |
| 512 | 892.0 us, measured VM control |

These are synthetic randomized q4 controls on a shared Xeon VM, not Ryzen 5600 measurements and not extracted Qwen weights. Width96 AVX2 controls measure 270.989 us per three projections at batch1 (90.33 us/projection) and 248.697 us for a four-lane batch (20.72 us/projection-token when amortized over four lanes). Even the amortized control remains above the user's 10.42 us/projection full-model allowance at 100 tok/s. VM timings are noisy because the machine is shared; they are controls, not stable hardware characterizations. The width96/128 inversion in this run is treated as noise/shape sensitivity, not as evidence that smaller width is slower.

## GPU analytical bounds and speculative break-even

At RX570's analytical 145.6 GB/s memory bandwidth, one width96 expert layer costs about 2.28 us for all three projections if bandwidth-perfect. The model charges the maximum of unique-expert memory traffic and position-scaled FP32 compute; dequantization/integer overhead is not included, so this remains an upper-bound kernel model. That single expert cost is small enough, but the full model still fails because dense weights, MTP draft/catch-up, attention/indexer traffic, and expert multiplicity dominate the step.

For width96 and random independent routing at 8K:

| verification positions | step time | accepted/s at 1.35 accepted | accepted/s at 2.0 accepted | accepted needed for 100/s | needed/batch |
|---:|---:|---:|---:|---:|---:|
| 2 | 16.44 ms | 82.1 | 121.6 | 1.64 | 0.82 |
| 3 | 19.72 ms | 68.4 | 101.4 | 1.97 | 0.66 |
| 4 | 22.98 ms | 58.7 | 87.0 | 2.30 | 0.57 |
| 8 | 35.81 ms | 37.7 | 55.8 | 3.58 | 0.45 |

Thus batch3 can cross 100 tok/s only if mean accepted tokens per verification step is close to 2.0 while routing reuse, draft cost, and rollback/catch-up remain favorable. No such acceptance distribution is measured. Batch1 cannot reach 100 even analytically in this model; batch1 width96 is only 77.87 tok/s before imperfect kernels and synchronization.

The direct-F16 indexer sensitivity is deliberately separate rather than hidden in the baseline. Replacing the current pooled-key path (`1280 bytes/key` including F32 materialization/scan) with direct F16 scan (`256 bytes/key`) reduces the 8K batch3 analytical step only from 19.723 ms to 19.535 ms at width96: required accepted tokens/step falls from 1.972 to 1.954 and assumed-1.35 throughput rises from 68.45 to 69.11 accepted tok/s. It is useful bottleneck elimination, not a 5x model speedup.

## Placement and memory residency

The placement optimizer treats text core+MTP+cache as GPU-mandatory and compares expert CPU execution, capacity-limited partial GPU residency, and full GPU residency. PLE and vision are host-resident in the conservative multimodal residency accounting. PLE execution is assumed to use exact hot-row caching; its logical lookup traffic is small, but uncached random-page latency is an additional unmeasured risk rather than a modeled component. Vision encoding/prefill is not part of the decode schedule. The optimizer reserves 0 or 512 MiB for runtime workspaces in separate rows.

At 8K with a 512 MiB runtime reserve, using the custom minimal expert layout:

- width96-144 full expert GPU residency is capacity-feasible, but width144 is marginal: stock-uniform padding adds 386,924,544 expert bytes across main+MTP and leaves only about 63 MiB of VRAM after the 512 MiB runtime reserve;
- width256 full expert residency is not feasible; only about 59.8% of expert bytes fit;
- width512 full expert residency is not feasible; only about 29.9% fit;
- because the CPU expert path is slow, partial residency for width256/512 collapses to single-digit throughput.

Cache+state residency is exact f16 accounting, not allocator measurement:

| context | main+MTP f16 cache/state bytes |
|---:|---:|
| 8K | 293,601,280 |
| 128K | 3,753,902,080 |
| 1M | 29,590,814,720 |

The strict profile remains impossible even before latency details. The smallest arithmetic complete artifact is width96: 8,262,855,904 bytes text-only or 9,165,678,048 bytes multimodal, already above combined strict RAM+VRAM capacity of 5,368,709,120 bytes. If experts are instead streamed from SSD, width96 batch1 active expert bytes alone are 106,168,320 per token, giving a 0.942 tok/s upper bound at 100 MB/s before dense/core/cache traffic. The exact f16 128K cache/state is 3,753,902,080 bytes, exceeding either strict RAM or strict VRAM individually; the 1M cache is 29,590,814,720 bytes and exceeds the full target machine's 24 GiB RAM before weights.

## llama.cpp variable-width support

Inspected upstream `llama.cpp` support is real but incomplete for this project:

1. `qwen4exp.cpp` reads `expert_feed_forward_length` into `n_ff_exp_arr` with scalar-or-array GGUF metadata, and `llama-model-saver.cpp` writes that array.
2. However the inspected loader calls `hparams.n_ff_exp()` without a layer index, so it uses layer0's value when constructing every block. Uniform reduced width is structurally representable; per-layer variable width is not actually honored until this becomes `hparams.n_ff_exp(il)`.
3. It constructs `ffn_down_exps` as `{n_ff_exp, n_embd, n_expert}` and either merged `ffn_gate_up_exps` as `{n_embd, 2*n_ff_exp, n_expert}` or separate gate/up tensors as `{n_embd, n_ff_exp, n_expert}`. For the audited shape this is down `{w,2048,256}`, merged gate/up `{2048,2w,256}` or separate `{2048,w,256}`. Stock GGUF therefore has no representation for asymmetric physical padding where gate/up remain width112/144 but down rows are padded to128/160.
4. q4_0/iq4_nl quantized input dimensions must be divisible by 32. In unmodified GGUF the practical representation is uniform padded width128/160 with zero-filled gate/up/down tails, which erases the width112/144 storage advantage. The custom minimal layout needs explicit logical-vs-physical width/stride metadata, activation padding or tail masking in the graph, and Vulkan mul-mat-id kernels that honor those strides.
5. Existing Vulkan shader generation includes iq4_nl and mul-mat/mul-mat-id paths, but this is not proof that nonstandard widths, batched routed execution, and gfx803 work correctly or fast. Production-shape validation remains **BLOCKED** without RX570.

## Vulkan and local microbenchmark status

Prepared, without model download:

- `vulkan/int4_routed_matvec.comp`: standalone q4_0-layout routed matvec control, replicated over 64 experts in the local script for GPU parallelism;
- `vulkan/qsa_f16_indexer.comp`: tiled direct-F16 QSA indexer control following the production BK64/BT8 shape, without mask traffic;
- `vulkan_phase8_bench.cpp`: minimal Vulkan runner;
- `int4_cpu_benchmark.cpp`: CPU control benchmark;
- `LOCAL_MICROBENCH.ps1`: local build/run script;
- `CMakeLists.txt`: build definition.

Shader compile validation on this VM passed with `glslangValidator` 11.8.0. The C++ runner passes compiler syntax validation. Runtime Vulkan execution is **BLOCKED** on this VM because no Vulkan device/instance is available. Even if llvmpipe appears on another machine, it must not be reported as RX570 evidence.

## Required next measurements

1. Run `LOCAL_MICROBENCH.ps1` on the Ryzen 5600 + RX570 machine.
2. Confirm the selected Vulkan device is the RX570/gfx803 and record driver/version.
3. Measure int4 routed matvec at widths96-512 and QSA F16 indexer at 2K/8K/32K keys.
4. Validate numerical output against the CPU reference before trusting timings.
5. Measure actual speculative acceptance/routing reuse on real prompts. Without those distributions, the break-even curve remains analytical.

## Final quantitative decision

- **Storage feasibility:** conditional arithmetic yes for custom-minimal width96/112 multimodal (9,165,678,048 / 9,939,527,136 bytes) and width128 text-only; stock-uniform width112 physically becomes width128 and fails multimodal 10 GB.
- **Quality feasibility:** unknown; no reduced-width end-to-end quality evidence exists.
- **Execution feasibility:** not proven and currently short of target; best feasible analytical point is width96 full-GPU experts at 68.45 accepted tok/s under assumed 1.35 accepted tokens per batch3 step.
- **Strict profile:** NO-GO by memory capacity before latency.
- **RX570 target execution:** BLOCKED until the local Vulkan benchmark is run on real hardware.
