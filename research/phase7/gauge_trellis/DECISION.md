# Phase 7 DECISION — SwiGLU Gauge Balancing and Trellis Rate-Distortion

## Verdict

**NO-GO** для tested bounded candidates.

**Gauge route: deprioritized.** Необходимой сильной неоднородности weight channels в Qwen4 experts не обнаружено. Exact reparameterization подтверждён численно, но balancing даёт только negligible или negative изменение functional error при одинаковых physical bytes.

**Trellis route: technically feasible on CPU, но quality NO-GO.** Upstream LookAtMyQuant row-trellis + incoherence + calibration-covariance LDLQ был реально выполнен на CPU для bounded subset. Лучший measured candidate `trellis1_upstream_ldlq_joint` занимает **1.015910 bpw**, но validation mean active-slot relative L2 **0.711308**, test mean **0.738671**, mean validation p90 **0.837476**. Это catastrophic relative to GO thresholds 0.05 mean / 0.10 p90.

**Representative complete-MoE/domain PASS: BLOCKED.** Измерены 4 calibration-frequency experts в каждом из слоёв 0/10/20/39 для scalar controls и 1 expert per layer для trellis. Python/JavaScript/Math coverage inside routed trellis slots is too small for reliable domain-specific conclusions. Это не full-model validation.

## Scope actually executed

- CPU only; GPU не использовался.
- Pinned original BF16 checkpoint `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Layers 0, 10, 20, 39.
- Top-4 experts per layer by calibration-only routing frequency: layer0 `[35,100,251,93]`, layer10 `[216,164,20,155]`, layer20 `[255,159,186,182]`, layer39 `[255,109,24,175]`.
- Real routed llama.cpp activations from the Phase 5/6 mixed corpus; exact `.domains` labels.
- Splits: calibration 612 rows, validation 204 rows, test 208 rows. Validation/test were not used for expert selection, covariances, scale vectors, permutations, bit allocation, quantization, or tuning.
- Measured slots: scalar/QMoE methods validation 1566, test 1531; trellis methods validation 491, test 461 because trellis was bounded to one expert per layer.

Evidence label: all functional numbers below are **MEASURED** for this bounded expert-subset protocol, but **SURROGATE** relative to full BF16 end-to-end model quality.

## Experiment 0 — necessary gauge conditions

Weight channels are close to homogeneous:

| quantity | mean per-expert CV | mean max/mean | interpretation |
|---|---:|---:|---|
| down-column RMS | **0.0489** | **1.206** | weak heterogeneity |
| up-row RMS | **0.0530** | **1.259** | weak heterogeneity |
| gate-row RMS | **0.0657** | **1.304** | weak heterogeneity |
| activation RMS | **0.6826** | **6.571** | strong heterogeneity |
| contribution norm | **0.7481** | **7.210** | strong heterogeneity |
| sensitivity | **2.534** | **34.927** | very strong heterogeneity |

Separate gate/up activation statistics are much more heterogeneous than weight rows: mean per-expert CV is **0.286** for gate preactivation RMS, **0.397** for SiLU(gate) RMS, **0.314** for up activation RMS, and **0.683** for their product. Global max/mean values: down RMS **1.594**, up RMS **1.634**, activation RMS **21.733**, contribution norm **24.747**, sensitivity **142.619**. Down-column q90/q10 is high (mean **13.88**) because q10 is near zero, but RMS/max row-scale heterogeneity is small; it does not create strong balancing leverage.

Calibration Pearson correlations:

- down RMS vs up RMS: **0.678**;
- activation RMS vs contribution norm: **0.896**;
- SiLU-gate RMS vs contribution norm: **0.790**; up-activation RMS vs contribution norm: **0.464**;
- sensitivity vs contribution norm: **0.847**;
- sensitivity vs down RMS: **0.059**;
- sensitivity vs up RMS: **-0.061**.

Thus sensitivity is mostly activation/contribution-driven, not weight-norm-driven. Joint up/down scale vectors vary only in range **0.837–1.159**. Down-RMS scales vary more (**0.685–1.518**), and sensitivity heuristic scales much more (**0.324–4.072**), but the latter is not supported by weight-channel structure.

## Experiment 1 — exact reparameterization

FP32 baseline здесь означает original BF16 values upconverted into FP32 arithmetic; отдельный FP32 checkpoint не скачивался и не использовался.

The implemented transform is the user-specified algebra:

`U'=S U`, `D'=D S^-1`, `G'=G`.

In exact algebra the SwiGLU expert function is invariant. In finite FP32 the measured nonzero reparameterized variants differ from identity only by numerical noise: mean validation relative error about **4.0–5.3e-7** depending on variant. Identity is exactly zero because it is bit-identical.

After rounding transformed U/D back to BF16, before any lossy quantization:

| variant | validation mean relative functional drift | test mean |
|---|---:|---:|
| identity | **0.0** | **0.0** |
| permutation only | **3.90e-7** | **4.00e-7** |
| joint up/down balancing | **0.002003** | **0.001979** |
| joint balancing + permutation | **0.002003** | **0.001979** |
| down-column RMS equalization | **0.002090** | **0.002075** |
| sensitivity-aware heuristic | **0.002138** | **0.002113** |

So the transform is mathematically correct, but BF16 rounding introduces a small nonzero drift. This drift is tiny relative to low-bit quantization error.

At the strict 1.125 bpw scalar control, gauge effects are small or harmful:

| method | validation mean | test mean | mean validation p90 |
|---|---:|---:|---:|
| scalar1 identity | **20.970** | **20.332** | **26.382** |
| scalar1 downrms | **20.544** | **19.924** | **25.802** |
| scalar1 joint | **20.853** | **20.234** | **26.125** |
| scalar1 sensitivity | **31.184** | **29.890** | **41.229** |
| scalar1 permutation | **20.982** | **20.360** | **26.402** |
| scalar1 joint+perm | **20.834** | **20.250** | **26.076** |

The best relative improvement, down-RMS scalar1, is only about **2.0%** relative error reduction and remains catastrophic. Joint balancing gives about **0.55%**. Sensitivity-aware scaling is harmful because its extreme scale range damages down-matrix quantization. Permutation gives no benefit.

A mechanistic reason is visible in the codec design: both scalar row-group affine and upstream row-trellis already normalize rows/groups. Scaling an entire up row is almost exactly absorbed by its row/group scale. Therefore the only possible leverage is redistribution inside down-matrix input groups. Since Qwen down/up weight channels are already homogeneous, little leverage exists.

## Experiment 2 — upstream trellis reproduction

Used upstream LookAtMyQuant commit `2d6dfc6528898fd09ed922d2edaad30aa6333cf4`:

- `RowTrellisCode(L=12,k=1,T=256,width=16,look=8)`;
- included EMA trellis table `trellis_L12_k1_T256_s0_ema.pt`, sha256 `cc851ed258c7a7a82ff28b00bacba0c93469608904ded3670815fa04ec08cde7`;
- input-only randomized Hadamard incoherence;
- FP16 per-row scales;
- block LDLQ using calibration covariance;
- CPU execution through `OPGRAPH_DEVICE=cpu`.

This is not a homemade QuIP/QTIP approximation. It is the existing upstream row-trellis implementation configuration. Dense reconstruction was used only for error evaluation; deployable representation is states/scales/rotation metadata. The shared 4096-entry FP64 trellis table has a 32,768-byte raw payload (34,542 bytes as the pinned serialized artifact) and is excluded from per-expert bits but reported in `PHYSICAL_LAYOUT.json` as shared deployment metadata.

A separate single-matrix probe with a random PSD covariance completed in **3.94 s**; the full bounded Phase 7 measurement run completed in **136.7 s**. Therefore CPU feasibility is established for this bounded size. Full-model quantization remains a separate compute/engineering problem and was not attempted.

Measured joint results:

| method | physical bytes/expert | bpw | projected E256x40 expert payload | validation mean | test mean | mean validation p90 |
|---|---:|---:|---:|---:|---:|---:|
| trellis1 upstream LDLQ identity | 399,472 | **1.015910** | **4.091 GB** | **0.713481** | **0.739856** | **0.839095** |
| trellis1 upstream LDLQ joint | 399,472 | **1.015910** | **4.091 GB** | **0.711308** | **0.738671** | **0.837476** |

Joint balancing gives only **0.30% validation** and **0.16% test** relative error reduction. This is negligible compared with the catastrophic error level.

Projected payload is a simple multiplication of measured per-expert bytes by 256 experts x 40 layers. It excludes non-expert weights, embeddings, attention, shared experts, metadata and runtime tables. It is **PROJECTED**, not a complete model size.

## Full rate-distortion controls

| method | bpw | validation mean | test mean | mean validation p90 | budget relation |
|---|---:|---:|---:|---:|---|
| trellis1 upstream LDLQ joint | **1.016** | **0.711** | **0.739** | **0.837** | expert-component rate below 1.184, but complete-model bpw not established; fails quality; exceeds multimodal 0.960 |
| QMoE1 entropy control joint | **1.136** | **20.853** | **20.234** | **26.125** | fits text-only bpw, catastrophic |
| scalar1 joint | **1.125** | **20.853** | **20.234** | **26.125** | fits text-only bpw, catastrophic |
| scalar mixed15 joint | **1.501** | **11.024** | **10.862** | **14.134** | diagnostic only, catastrophic |
| scalar mixed20 joint | **2.001** | **2.718** | **2.642** | **3.656** | diagnostic only, catastrophic |
| scalar2 joint | **2.125** | **1.070** | **1.051** | **1.282** | diagnostic only, catastrophic |

No candidate satisfies the multimodal **≤0.960 bpw** budget. Trellis1, scalar1 and QMoE1 have expert-component rates below the text-only **≤1.184 bpw** reference, but complete-model bpw is not established because non-expert tensors are outside this screen; all fail the quality gate by more than an order of magnitude.

The QMoE1 control uses the Phase 6 exact Huffman/scalar accounting path. Its measured physical bpw is slightly above scalar1 bitpacking because the 1-bit symbol distribution is close to balanced and entropy coding cannot overcome metadata/padding. Phase 6 VQ results were not rerun to avoid repeating the explicitly prohibited generic VQ sweep. For external context only, on the different Phase 6 expert subset and partial-mixture metric the best strict `vq_d4_k16_resid_joint2pct` had **1.111 bpw**, validation mean **0.762**, p90 **0.848**; even `vq_d4_k256` at **1.950 bpw** had validation mean **0.460**. These are not same-subset or same-metric controls, but they show that the catastrophic Phase 7 trellis result is consistent with the earlier low-bit VQ failure rather than a gauge-specific anomaly.

## Domain coverage

Trellis errors are uniformly catastrophic rather than concentrated in one measured domain, but coverage is not adequate for a domain PASS. Example identity trellis domain means: English **0.708** (143 slots), Russian **0.726** (160), Polish **0.722** (554), JSON/tool **0.721** (83), math **0.773** (9), Python **0.764** (2), JavaScript **0.566** (1). Python/JavaScript/math sample counts are too small to support a claim of no catastrophic domain regression.

## Fused decode feasibility

The evaluated trellis representation does not require hidden dense BF16 weights at inference. Required runtime components are trellis state decoding, row scales, input rotation application, and projection accumulation. Dense matrices were materialized only inside the measurement harness. A fused CPU decoder was not implemented; decode tok/s, peak RSS, random-access latency and end-to-end load time remain unmeasured. Since quality already fails, no decoder engineering was justified.

## Hypotheses falsified or weakened

1. **Strong SwiGLU weight-channel imbalance in Qwen4 experts:** not observed in the measured layers/experts.
2. **Gauge balancing as a major low-bit win:** unsupported; best effect is negligible at catastrophic error levels.
3. **Sensitivity-aware scaling heuristic:** explicitly harmful at scalar1.
4. **Intermediate-channel permutation for grouping outliers:** no measurable benefit in this bounded screen.
5. **1-bit row trellis as a near-quality-preserving expert codec:** falsified for this bounded Qwen4 expert subset despite real routed activations and upstream implementation.

## What remains inconclusive

- Full official QTIP variants with different trellis widths/lookaheads, optimal Fisher allocation, output rotations, or full calibration corpora.
- Full end-to-end BF16 teacher quality, NLL/KL/top-p agreement, long context, runtime memory and decode speed.
- Whether above-2-bit or nonuniform trellis allocations can reach acceptable quality; they are outside the strict sub-1.2 bpw target and were not scaled because the strict candidate failed.
- Complete-model storage feasibility, because attention, shared experts, embeddings, norms and other non-expert tensors are outside this screen.

## Final answer

**GO/NO-GO: NO-GO.**

Gauge balancing is mathematically valid but not useful enough on measured Qwen4 experts because the necessary weight-channel heterogeneity is absent. Upstream 1-bit trellis is physically compact and CPU-feasible, but its routed functional error is catastrophic. Neither route currently supports a standalone ≤10,000,000,000-byte quality-preserving Qwen4 model.
