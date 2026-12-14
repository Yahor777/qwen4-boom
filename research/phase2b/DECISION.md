# Phase 2B decision

## Formal decision

**NO-GO for Phase 3 / production runtime under the original constraints.**

This is not a claim that the problem is mathematically impossible in all conceivable representations. It is the evidence-backed decision that no measured hypothesis currently justifies production implementation. Continuing runtime work now would optimize a system whose core compression and bandwidth assumptions are unsupported.

## Answers to the required questions

### 1. Is joint compression better than independent compression?

Not demonstrated. Cheap neighbor compensation did not meet the >=20% held-out improvement screening threshold and sometimes worsened error. This is a negative/inconclusive screen, not impossibility proof.

### 2. Can expert width be reduced 2x-4x while preserving quality?

Not with measured cheap structured pruning. Width 256 (2x) gives 39-57% routed-output error; width 128 (4x) gives 55-73%. These are pre-propagation layer errors, so end-to-end quality preservation is implausible without strong corrective training evidence.

### 3. Can active expert count be reduced without severe output error?

Not with static/fixed low-k truncation. Even k=6 causes 18-33% routed-output error. Dynamic top-k remains possible for compute adaptation but does not reduce stored size and currently lacks quality evidence.

### 4. What are the strict SSD/cache bounds?

Exact-object fractional LP gives an optimistic relaxation, not a strict system limit. At 1 GiB on the bounded 32-token trace, LP miss traffic is 80.75 MB/token and bandwidth-only upper bound 1.238 tok/s. In the 64-token stability check, the optimistic 4 GiB bound improves only to 59.78 MB/token and 1.673 tok/s. Necessary target is <1 MB/accepted token for 100 tok/s at 100 MB/s.

### 5. Does speculative decoding solve bandwidth?

No. Even a perfect non-overlapping 32-token window still requires about 92.9 unique expert MB per position on the bounded trace. At realistic effective acceptance this worsens. Speculation can hide latency or reuse experts but cannot create the missing bandwidth.

### 6. Is PLE below 3.5 decimal GB with <=1% degradation possible?

Not demonstrated. All tested head-level mixed allocations at about 3.36 GB exceed 1% WikiText degradation. Broader probes reveal catastrophic math degradation: +15.72% even for all-rows scalar 2-bit, +26.11% for mixed heads 0,1,2, and +30.70% for scalar 1-bit relative to BF16 PLE.

### 7. What is the best confirmed compressed size with bounded quality evidence?

ISTA IQ3_XXS core + scalar 2-bit PLE: about 19.53 GiB / 20.97 decimal GB, WikiText heldout PPL +1.21%. This is bounded numerical evidence only, not complete capability proof.

### 8. How far is that from 10 GB?

About 10.97 decimal GB over the target before metadata/container overhead. In relative terms the measured candidate is about 2.10x the 10 decimal GB target. Nominally fitting below 10 GB requires expert width <=25% plus 1-bit PLE, a configuration with severe measured degradation in both components.

### 9. Is there a plausible path to 100+ accepted tokens/s?

No measured plausible path. Optimistic expert traffic alone is roughly 80-93 MB/token even under idealized cache/speculation assumptions, versus the necessary <1 MB/accepted token. Compute, latency, dense weights, KV/state, staging and RX570/Vulkan constraints are additional unresolved costs.

### 10. What mathematical hypothesis should be tested next if research continues?

The only hypotheses worth further research are training-aware or representation-changing methods, not post-hoc cheap truncation:

1. joint expert pruning/quantization optimized against downstream held-out loss with enough diverse calibration data;
2. learned residual/correction experts or low-rank correction with exact byte accounting;
3. predictive expert layout/prefetch only after quality-preserving compression reduces bandwidth below capacity;
4. PLE quantization using domain-aware calibration plus row/group mixed precision, if hidden math/code degradation can be eliminated.

None currently passes screening.

### 11. What should not be continued?

Do not continue as primary directions:

- production runtime construction;
- count-based Belady approximations presented as strict bounds;
- head-level PLE mixed precision based on WikiText-only validation;
- cheap static expert width pruning at 2x-4x without retraining evidence;
- fixed low-k expert truncation as a quality-preserving approximation;
- treating speculative decoding as a solution to insufficient bandwidth.

### 12. What data are still missing?

- full end-to-end quality for combined compression candidates;
- execution correctness and capability tests for code/math/tool use;
- real autoregressive routing traces across domains and long contexts;
- RX570/Vulkan microbenchmarks and end-to-end memory measurements;
- confidence intervals and bootstrap uncertainty for layer-level pruning errors;
- downstream logit sensitivity for pruned experts;
- strict lower/upper cache bounds on long realistic traces;
- systematic interaction between expert pruning and PLE quantization errors.

## Required next gate

Any future continuation should remain research-only until a candidate simultaneously demonstrates:

1. total serialized size <=10 decimal GB including metadata;
2. broad held-out quality degradation <=1% or explicitly user-accepted threshold;
3. optimistic expert traffic <1 MB/accepted token or a validated mechanism reaching it;
4. memory accounting within 2 GiB RAM + 3 GiB VRAM;
5. arithmetic/system evidence compatible with RX570-class execution.

No current candidate satisfies even the first two together.
