# Phase 9 PLAN — shared activation subspaces and nonlinear expert reconstruction

CPU-only. GPU forbidden. Full BF16 checkpoint must not be downloaded. Branch `devin/phase9-expert-subspaces`; main unchanged.

## Frozen constraints

- Complete-model provisional main-expert budget: **3,663,334,656 bytes** decimal.
- Expert tensor count: `40*256*3*2048*512 = 32,212,254,720` original parameters.
- Average maximum expert rate under that provisional budget: approximately **0.9098 bits/original parameter**.
- Shared bases, expert factors, scales, codebooks, indices, alignment and metadata must be counted separately. Nominal no-metadata formulas are diagnostic, not deployment proof.
- Mixed7 PLE is provisional arithmetic only, not quality-approved.

## Frozen split and evidence rules

Use the Phase 8 canonical full capture and its contamination-safe whole-chunk split. Documents crossing independently reset chunk boundaries are excluded; chunk-start rows are excluded. Calibration alone may fit covariance/bases/quantization scales. Validation and test are evaluation only.

Evidence labels:

- `MEASURED`: actually computed on local routed activations and pinned BF16 slices.
- `PROJECTED`: arithmetic scaling to 40x256 experts.
- `ANALYTICAL`: formula or necessary condition.
- `SURROGATE`: local GGUF capture rather than full-BF16 teacher end-to-end inference.

## Experiment gates

Experiment 1 gate for continuing to Experiment 2:

- physically feasible unquantized shared input projection must reach validation mean active-slot relative L2 <=0.05 and p90 <=0.10 for at least the high-frequency and multilingual/math representative experts at a rank feasible within the provisional budget after conservative metadata overhead; and
- validation/test transfer must not catastrophically diverge from calibration.

If the best unquantized feasible-rank projection is already catastrophic, Experiment 2 is STOP. Low-bit implementation is then pointless because quantization can only add error unless a separately proven error-correction mechanism offsets it.

Experiment 3 low-bit controls are run independently because they are needed as correct baselines, but they are not evidence that the shared-subspace architecture works.

Experiment 4 mixture correction is a bounded diagnostic. Oracle corrections are explicitly non-deployable. Deployable corrections must use only runtime inputs available without teacher outputs.

## STOP conditions

- STOP Experiment 2 if unquantized input projection at feasible ranks has validation mean >0.05 or p90 >0.10.
- Do not claim full-MoE/domain PASS when coverage is insufficient; use BLOCKED.
- Do not call calibration PCA energy quality evidence.
- Do not use teacher outputs or future logits as deployable inputs.

## Required outputs

Artifacts in `results/phase9/expert_subspaces/` and reports in `research/phase9/expert_subspaces/`: `INPUT_SPECTRA.npz`, `SHARED_BASIS_ORACLE.csv`, `ASYMMETRIC_RATE_BUDGET.csv`, `OPTIMIZED_LOWBIT_CONTROLS.csv`, `MIXTURE_RESIDUAL_STRUCTURE.csv`, `COMPENSATION_PARETO.csv`, `PHYSICAL_LAYOUT.json`, compact position-aligned residuals when a candidate survives, `AGENT4_HANDOFF.md`, `DECISION.md`, `REPRODUCE.md`.
