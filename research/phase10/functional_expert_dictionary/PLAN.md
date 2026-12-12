# Phase 10 PLAN — Functional Mixture Reconstruction and Expert Dictionary Surgery

CPU-only. GPU forbidden. No full BF16 checkpoint download; pinned first-dimension expert slices only.

## Pre-registered gates

Experiment 1/2 gate (before Experiment 3/4/5):

- Oracle mixture reconstruction with a deployment-relevant constraint (sparse OMP/NNLS at most 8 selected experts per token) must reach validation mean active-row relative L2 <= 0.05 and p90 <= 0.10 at half dictionary size (k<=125) before quantization; AND
- the result must transfer validation approximately test.

If even the non-deployable oracle fails substantially at feasible dictionary sizes, STOP this family and quantify the minimum required expert count. Do not train a deployable router to imitate an inadequate oracle.

Historical 0.05/0.10 gates are screening heuristics, not proofs of downstream quality.

## Evidence labels

- MEASURED_ORACLE: exact BF16 expert outputs on surrogate-capture hidden inputs; per-token oracle coefficients are non-deployable diagnostics.
- SURROGATE_CAPTURE: hidden inputs come from the local GGUF research model capture, not a full-BF16 teacher forward pass.
- ANALYTICAL: byte/FLOPs accounting.

Nothing here is end-to-end validation.

## Method sketch

1. Layer 10 bounded slice. Frozen contamination-safe splits inherited from Phase 8/9 (whole independently reset chunks assigned indivisibly; cross-chunk documents excluded).
2. Download the union of experts routed in probe rows plus frequency-dictionary members; exact BF16 expert outputs for needed (expert,row) pairs.
3. Exact reference mixture Y(x) = sum of renormalized top8 router-weighted expert outputs.
4. Dictionary selection on calibration only: frequency, output-influence, functional-diversity greedy k-center, OMP-MoE-style cooperative greedy, random control.
5. Oracle coefficient methods per token: restricted router, renormalized router, NNLS over dictionary, simplex-constrained, sparse OMP+NNLS <=8, unconstrained least squares diagnostic.
6. Quantify minimum required expert count curve k in {16,32,62,83,125,172,256}.
7. Physical accounting at exact packed bytes for 2/3/4-bit survivors; quantization only if structural oracle passes.

Experiment 3/4/5 are conditional and will not run if the oracle fails.
