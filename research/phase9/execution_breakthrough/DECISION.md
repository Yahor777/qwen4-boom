# DECISION — Phase 9 execution breakthrough

## Вердикт

**NO-GO как качественно допустимая complete standalone модель сегодня.** При этом Phase 9 нашёл принципиально новый execution-breakthrough candidate, которого не было в Phase 8: **wide exact speculative verification через DFlash2**. Он арифметически может преодолеть dense-bandwidth wall native MTP, но текущий target compression всё ещё quality-failed, Vulkan/RX570 implementation отсутствует, а acceptance quantized draft не измерена.

Наиболее сильный **physically plausible execution-only** маршрут:

- target: full-width QMoE-like width512 routed experts с measured layer10 rate 0.907429 bpw, projected storage только как sensitivity;
- drafter: DFlash2 for Qwen4-35B-A3B, native MTP удалён;
- draft weights: INT8/INT4 projected compact representation;
- verification width: 8;
- exact rejection sampling обязателен;
- execution: full GPU-resident core/experts/drafter при 8K, PLE/engram и vision host-resident до использования;
- multimodal artifact: complete serialized total без скрытых external weights.

Это **не quality-safe route**: current QMoE sub-1-bit quality закрыт PR30, а reduced-width route закрыт/не подтверждён PR29.

## Главный численный результат

Canonical sensitivity: RX570 assumed bandwidth 145.6 GB/s, effective FP32-equivalent 2.55 TFLOP/s, aggregate-frequency independent routing, 8K context, batch width8, DFlash2 INT8 projected payload, full-width QMoE target:

The indexer model uses the verified compression ratio4 (2,048 pooled keys at 8K), replacement drafters are not charged for native-MTP serial draft/catch-up attention, and DFlash2 residency uses its own 2048-token draft KV cache rather than the removed native-MTP cache.

| metric | value |
|---|---:|
| complete multimodal bytes | 9,698,502,096 |
| margin to decimal 10GB | 301,497,904 |
| verification step | 29.006 ms |
| required accepted tokens/step for 100 tok/s | 2.901 |
| external DFlash2 pooled AL T=1 | 4.354 |
| analytical throughput at AL4.354 | 150.1 accepted tok/s |
| analytical throughput at 75% of external AL | 112.6 accepted tok/s |
| analytical throughput at 50% of external AL | 75.1 accepted tok/s |
| optimistic roofline step / throughput at AL4.354 | 26.518 ms / 164.2 accepted tok/s |
| memory traffic per verification iteration | 3,316,117,726 bytes |
| memory traffic per external accepted token | 761,625,569 bytes |
| FP32-equivalent compute per verification iteration | 67,621,769,216 FLOPs |
| projected GPU decode residency at 8K | 6,187,593,200 bytes |
| projected host residency for PLE+vision+metadata | 3,794,024,416 bytes |
| logical PCIe PLE traffic per step | 2,304 bytes |
| one-time startup GPU weight load, excluded from decode | about 5.904 GB before cache |

INT8/INT4 draft bytes are **payload-only lower bounds**, not final serialized exact formats. BF16 DFlash2 exact measured HF artifact is 790,326,352 bytes; with full-width QMoE no-MTP multimodal target it gives 10,093,669,664 bytes and misses 10GB by 93,669,664 bytes. Therefore minimum additional storage improvement for BF16 route is only 93,669,664 bytes, but quantized draft metadata/scales must fit inside the 301,497,904 byte INT8 margin.

Reduced-width INT4 route is arithmetically easier but quality-blocked:

| target/drafter | bytes | margin | canonical analytical accepted tok/s at external AL4.354 |
|---|---:|---:|---:|
| width96 + DFlash2 BF16 | 9,837,262,384 | 162,737,616 | 154.9 |
| width96 + DFlash2 INT8 projected | 9,442,094,816 | 557,905,184 | 165.5 |
| width112 + DFlash2 INT8 projected | 10,197,069,536 | -197,069,536 | 160.6 |
| width112 + DFlash2 INT4 projected | 9,999,490,144 | 509,856 | 160.6 |

Width112/INT4 projected margin is only 509,856 bytes before scales/metadata/alignment and therefore is not robust evidence of a real serializable artifact.

## Почему это новый breakthrough, а не повторение Phase 8

Native MTP width96 batch3 в той же canonical sensitivity имеет step 19.684 ms. Для 100 tok/s ему нужно 1.968 accepted tokens/step; при assumed 1.35 он даёт только 68.59 accepted tok/s. DFlash2 меняет структуру задачи: verification width8 амортизирует dense weights по большему числу позиций, а внешний pooled AL 4.354/4.664 создаёт достаточный запас. В canonical full-width QMoE sensitivity memory traffic за iteration равен 3.316GB, но из-за AL4.354 падает до 0.762GB/accepted token против примерно 2.123GB/assumed accepted token у width96 native MTP batch3. Даже uniform independent expert routing не закрывает маршрут в canonical model, потому что batch8 переводит bottleneck с expert memory traffic на dense/expert compute.

DFlash2 artifact facts:

- repo [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2);
- architecture `DFlash2DraftModel`, 5 causal GQA layers;
- 395,158,784 BF16 parameters;
- exact HF used storage 790,326,352 bytes;
- block size8: anchor + 7 proposals;
- target layer taps `[19,23,27,31,35]`;
- sliding window 2048, draft KV 5,120 bytes/token BF16;
- external pooled AL: 4.354 at T=1.0, 4.664 greedy, measured on GB300/NVFP4 target with 40,960-token serving context;
- implementation borrows target embedding and LM head; `candidate_topk` projects draft hiddens through target LM head.

No hidden additional model weights are required beyond target + draft, but runtime implementation must explicitly supply target hidden taps, embedding and head.

## Dense tensor ledger result

Exact target-verification dense weight traffic remains **1,569,460,736 bytes/step**. Including three embedding rows and three logical PLE row lookups gives ledger total **1,569,465,056 bytes/step**. Component shares:

| component | bytes/step | share |
|---|---:|---:|
| Gated DeltaNet | 574,364,160 | 36.60% |
| LM head | 290,553,856 | 18.51% |
| hyper-connections | 278,036,480 | 17.72% |
| sparse attention | 213,678,080 | 13.61% |
| shared experts | 86,835,200 | 5.53% |
| routers | 83,886,080 | 5.34% |
| PLE projections | 42,106,880 | 2.68% |

Native MTP adds large dense rereads: output head draft rereads are 572,129,280 bytes per batch3 iteration and MTP non-expert draft/catch-up reads are 101,422,080 bytes. DFlash2 uses one target-head projection per parallel draft block rather than two sequential native draft head rereads, but adds its own draft weight traffic.

Fusion cannot remove exact dense weight reads. Removable intermediate activation traffic is only megabyte-scale per step, far below 1% of step latency; it matters only as part of kernel fusion correctness/efficiency. Exact execution cannot discard mathematically used dense weights. Therefore the exact dense breakthrough is not compression of dense traffic; it is **amortizing the same dense weights across more verified positions** while keeping compute below the roofline.

## Routing temporal reuse result

Measured temporal evidence is limited but nonzero:

- Phase2 bounded exact calibration trace summary: mean adjacent same-layer top8 overlap fraction 0.4596196183953033.
- This implies window2 unique experts/layer = 12.323, versus 14.310 for aggregate-frequency independent positions and 15.750 for uniform independent positions; perfect oracle is 8.
- Windows3/4/8, weighted overlap, autocorrelation, domain-specific reuse and draft-vs-teacher-forced differences remain UNKNOWN because the raw position-aligned trace is absent.
- Coordinator-provided batch3 aggregate marginal expectation 22.8395 was used where applicable. Repository imatrix aggregate independent sensitivity gives 19.702; these are different marginal captures/models, not temporal measurements.

Canonical full-width QMoE + DFlash2 batch8 is compute/roofline dominated, so routing reuse does not change the canonical step in `GLOBAL_FEASIBILITY.csv`. Frequency concentration alone is not the execution breakthrough. Temporal reuse remains important for memory-bound int4-width variants and for realistic kernels, but cannot be honestly extrapolated beyond adjacent overlap without a new capture.

## Hardware thresholds under the analytical model

For full-width QMoE + projected INT8 DFlash2 at 8K, assuming exact speculative verification and no additional overheads beyond the model:

| requirement | threshold |
|---|---:|
| application bandwidth needed at external AL4.354 | 76.16 GB/s |
| application bandwidth needed at 90% external AL | 84.63 GB/s |
| application bandwidth needed at 75% external AL | 101.55 GB/s |
| bandwidth route at 50% external AL | infeasible even at theoretical 224 GB/s |
| FP32-equivalent compute needed at 145.6 GB/s and AL4.354 | 1.55 TFLOP/s |
| FP32-equivalent compute needed at 145.6 GB/s and 75% AL | 2.07 TFLOP/s |

These are optimistic roofline thresholds, not measured RX570 capabilities. Attention compute, dequantization overhead, kernel launch/sync, allocator fragmentation, PCIe host-device overlap inefficiency, rollback details and vision prefill are not fully measured. Real requirements can only be equal or worse.


## Strict low-resource profile

Strict profile remains separately impossible and is not substituted for the actual Ryzen/RX570 target. Even the smallest projected width96+INT4-draft multimodal artifact, 9,244,515,424 bytes, exceeds combined strict RAM+VRAM (5 GiB = 5,368,709,120 bytes) by 3,875,806,304 bytes before runtime buffers. F16 cache/state estimates from Phase8 are about 3,753,902,080 bytes at 128K and 29,590,814,720 bytes at 1M, already exceeding strict RAM before model weights. Therefore no Phase9 execution route can satisfy strict 2GiB RAM/3GiB VRAM/128K–1M simultaneously.

## Counterexamples and blockers

1. **Target quality counterexample remains decisive.** PR30 closes current QMoE sub-1-bit and mixed-rate PLE as quality-safe candidates. PR29 closes tested narrow-output width route as quality-feasible direction. Nothing in Phase9 repairs target quality.
2. **Exactness of speculative sampling is unproven locally.** If implementation uses approximate sampling, final distribution may change. Exact rejection sampling must be bitwise/logitwise tested, including ties, masks, boundary cases and rollback. SpecForge explicitly notes that the runtime must use proposal probabilities corresponding to its selector/sampling path for exact rejection sampling; the selector itself is not an acceptance test.
3. **External acceptance is not target evidence.** AL4.354/4.664 was measured on GB300 with NVFP4 target at 40,960 context, not RX570 with this compressed artifact or 8K target profile.
4. **Quantized draft acceptance unknown.** Exact verification protects target distribution only if correct, but INT8/INT4 draft compression can reduce AL. At 75% external AL the route still analytically exceeds100; at50% it fails.
5. **Vulkan/RX570 implementation absent.** Published DFlash2 implementations are SGLang/FreeToken-oriented and use CUDA-centric kernels/runtime assumptions. No production Vulkan Polaris implementation exists here.
6. **Dense compute may dominate.** Batch8 amortizes memory but multiplies dense matmul FLOPs. If quantized dequantization cannot execute near the assumed FP32-equivalent roofline, throughput falls.
7. **QMoE entropy decode is not a proven GPU kernel.** The full-width QMoE row uses measured compressed bytes as memory traffic, but variable-length dictionary/bit decode work is not included as a separate measured kernel. PR25 already showed the CPU dictionary decoder is far too slow; a parallel Polaris/Vulkan decoder is an unsolved implementation risk, not a detail.
8. **Full context/memory target not solved.** 128K–1M cache/state remains impossible for strict profile; Phase9 initial execution target is only 8K.
9. **Vision is serialized/accounted but not execution-validated.** Multimodal capability preservation has no end-to-end evidence.

## Strongest surviving route and exact status

**Execution-only survivor:** full-width QMoE-like target + compact exact-verified DFlash2, because it avoids architectural width reduction and keeps draft compression mathematically safe under exact rejection sampling.

**Project status:** still NO-GO because target compression quality is falsified and hardware/acceptance implementation evidence is missing. This is not a contradiction: the result means the bottleneck has shifted from “100 tok/s is arithmetically impossible under native MTP” to “a speculative execution schedule can be arithmetically sufficient, but quality-preserving target compression and Vulkan implementation are unresolved.”

## Next cheapest falsification experiment

Run `LOCAL_MICROBENCH.ps1` on the actual RX570 machine before writing production kernels:

1. measure physical q4 routed matvec application bandwidth/compute and validate numerical output;
2. measure QSA FP16 path; if unsupported, measure FP32-arithmetic fallback;
3. record device name, driver, memory heaps, Vulkan timestamp versus wall-clock timing;
4. if real application bandwidth is below ~76GB/s or FP32-equivalent dense throughput below ~1.55TF/s even before unmodelled overhead, close the canonical execution route immediately.

If microbenchmarks pass those thresholds, the next falsification is a small exact-speculative correctness prototype on surrogate logits: prove DFlash-style block verification, exact rejection sampling, GDN/state rollback and LM-head reuse semantics before any large model download or production kernel expansion. Acceptance of INT8/INT4 draft must then be measured against target hidden states; do not assume external BF16 AL transfers.
