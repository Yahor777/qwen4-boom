# Phase 9 reproduction — shared activation subspaces

CPU-only. Do not attach or use GPU. Do not download the full BF16 checkpoint.

## Inputs

The canonical run reuses the Phase 8 full activation capture:

```text
/home/ubuntu/repos/qwen4-boom/data/phase8_activation_dump_full
```

That capture is self-describing through `capture_manifest.json` and co-located corpus/domain metadata. The oracle validates the selected corpus and domain-label files by sha256 before use. Original expert weights are fetched only as small pinned first-dimension slices from `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` through `HfStreamingCheckpoint`; the full checkpoint is never materialized.

The bounded full-top8 mixture probe downloads only the union of expert slices routed on 24 layer-10 probe rows. This is still a small slice subset, not a checkpoint download.

## Run

From the repository root:

```bash
PYTHONPATH=src:. python3 experiments/phase9/expert_subspaces/run_phase9_expert_subspaces.py \
  --activation-dump data/phase8_activation_dump_full \
  --outdir results/phase9/expert_subspaces \
  --max-expert-slots 256
```

Expected CPU-only runtime on the current VM is tens of minutes because input-subspace projection is evaluated for multiple bases, ranks, layers and experts. Peak memory is bounded by retaining only projected outputs needed for residual diagnostics rather than every intermediate tensor.

Tests:

```bash
PYTHONPATH=src:. pytest -q tests
```

## Outputs

Primary outputs are written to `results/phase9/expert_subspaces/`:

- `INPUT_SPECTRA.npz` and `INPUT_SPECTRA.csv`
- `SHARED_BASIS_ORACLE.csv`
- `ASYMMETRIC_RATE_BUDGET.csv`
- `OPTIMIZED_LOWBIT_CONTROLS.csv`
- `MIXTURE_RESIDUAL_STRUCTURE.csv`
- `COMPENSATION_PARETO.csv`
- `POSITION_ALIGNED_RESIDUALS.npz`
- `PHYSICAL_LAYOUT.json`
- `DATA_AUDIT.json`

`DATA_AUDIT.json` records input hashes, split counts/metadata, weight hashes, exact calibration use, validation/test restrictions, runtime and the git commit used for the measurement.

## Interpretation rules

- `SHARED_BASIS_ORACLE.csv` is a projection oracle/diagnostic, not a deployable model.
- Calibration PCA energy is not quality evidence. Nonlinear heldout output error is the relevant screen.
- Full-top8 rows marked as tiny probe are exact at those positions but not representative coverage.
- Low-bit controls are actual encode/decode evaluations, but only for the bounded high-frequency expert subset.
- Validation/test rows are never used to fit covariance, bases, clipping, scales, thresholds, codebooks or correction coefficients.
