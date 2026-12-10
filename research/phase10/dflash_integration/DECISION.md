# Phase 10 — DECISION: DFlash2 integration and hardware feasibility

## Вердикт

**CONTINUE, но NO-GO для quality-safe/performance-proven complete artifact.** Corrected optimistic bounds do **not** mathematically exclude 100 tok/s, поэтому stop condition не активирован. Однако low-end external acceptance MT-Bench AL2.785 при corrected realistic width8 projection остаётся около или ниже 100 tok/s depending on unresolved GDN replay/quantization cost, а end-to-end RX570 evidence отсутствует.

## Corrected execution facts

PR33 overcharged DFlash2 selector memory as if both vocabulary-sized selector tables were streamed every block. Actual graph gathers at most 209 rank256 rows per width8 block. At the same time PR33 omitted draft attention FLOPs, selector activation traffic, target-feature injection и GDN recurrence FLOPs; one selector-hidden projection was double-counted in the first Phase10 pass and is corrected here. Net correction is small, not a breakthrough: Q8 logical FP32-equivalent width8 draft cost remains **5.168ms** at 2.55TFLOP/s before dequantization/synchronization. Corrected total width8 realistic projection is **28.800ms/step**, requiring **2.880** accepted tokens/step. At MT-Bench AL2.785 this is **96.7 tok/s**, below target; at pooled/external T=1 AL4.354 it is **151.2 tok/s**. The corrected optimistic compute roofline is **26.312ms/step** (required AL **2.631**, AL2.785 -> **105.8 tok/s**), while the memory-only lower bound is **23.812ms/step** (required AL **2.381**). Therefore the stop condition is not triggered, but the margin is small and depends on unvalidated quantized-kernel behavior.

External acceptance values are BF16 drafter + NVFP4 target on GB300 at concurrency64. They are not transferable acceptance measurements for a QMoE/PLE compressed target on RX570. MT-Bench AL2.785 is dangerously close to break-even and cannot prove target feasibility.

## Routing reuse

SHA256 verification: `e045662a2c9514e592f64292a296ba3292775700674934030683178033fe0943`; manifest match: `True`. Ordered capture contains 5 contiguous 512-position documents, 2560 positions total. Layer10 width8 non-overlapping-window mean unique experts is **26.172** vs independent-frequency expectation **48.775** and uniform **57.421**. Weighted adjacent-window overlap is **0.5566** of expert slots vs **0.3638** independent-frequency and **0.2036** uniform controls. This is real temporal locality, but measured only for layer10 and five bounded documents; it must not be extrapolated to all 40 layers. In the current full-width QMoE analytical schedule expert compute already dominates memory at width8, so measured reuse mainly reduces memory pressure/residency traffic, not the canonical FP32-equivalent compute bottleneck.

## Storage frontier

Exact real GGUF metadata changes the budget: Q8_0 DFlash2 is **431,124,512 bytes**, not the 395,158,784-byte idealized payload projection; Q4_K_M is **240,356,608 bytes**. Both include about 10.95MB metadata/padding, much of it tokenizer metadata. No deduplication is counted as free.

Exact configurations:
- mixed6 PLE + QMoE experts + Q8 DFlash2: **9,749,195,216 bytes**, margin **250,804,784**;
- mixed6 PLE + QMoE experts + Q4_K_M DFlash2: **9,558,427,312 bytes**, margin **441,572,688**;
- base17 fixed-row minimal PLE + QMoE experts + BF16 GGUF DFlash2: **9,944,700,816 bytes**, margin **55,299,184**;
- base17 nested-index PLE + QMoE experts + BF16 GGUF DFlash2: **9,965,951,296 bytes**, margin **34,048,704**;
- mixed6 PLE + QMoE experts + BF16 GGUF DFlash2: **10,119,554,736 bytes**, storage fail.

The coordinator's approximately 9.934GB BF16/base-PLE number omitted PLE metadata and real GGUF draft metadata. Neither configuration is quality-approved.

## Exactness and integration

Greedy verification can be exact. Probabilistic upstream DFlash2 is not automatically disproven by top-k support: normalized top-k proposals can be exact if the sampler and verifier use the same conditional probabilities. That consistency is source-plausible but not end-to-end proven here, so deterministic greedy remains the only exactness claim with a simple proof. Feature capture metadata is inconsistent and currently relies on a hardcoded 35B_A3B fallback; this must be fixed for a custom compressed target.

## Adaptive width

A causal width policy using only past observed acceptance is possible in principle, but upstream has no validated implementation. Width1/2/4/8 projections show lower width reduces step cost, but required acceptance and actual acceptance are unknown. No accepted_tokens/wall_time measurement exists; adaptive speed claims are BLOCKED, not negative evidence.

## Hardware

No CUDA-only DFlash2 op was found. Vulkan source support exists for the required ops, including GDN replay. RX570 execution, memory allocation, synchronization, q4/q8 kernel performance and end-to-end throughput remain **BLOCKED**. No target measurements were invented.
