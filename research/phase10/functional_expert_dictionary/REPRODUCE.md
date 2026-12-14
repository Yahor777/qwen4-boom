# Phase 10 reproduction — functional expert dictionary oracle

CPU-only. Do not attach or use GPU. Do not download the full BF16 checkpoint.

## Inputs

Reuses the Phase 8 full activation capture (`data/phase8_activation_dump_full`), self-describing through `capture_manifest.json`; corpus and domain labels validated by sha256. Original expert weights are pinned first-dimension slices from `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` — only layer-10 experts routed in probe rows (224 of 256 in the canonical run), never the full checkpoint.

## Run

```bash
PYTHONPATH=src:. python3 experiments/phase10/functional_expert_dictionary/run_phase10_dictionary_oracle.py \
  --activation-dump data/phase8_activation_dump_full \
  --outdir results/phase10/functional_expert_dictionary
```

Measured runtime ~299 s CPU-only (most layer-10 slices already cached; first-time downloads add minutes). Peak RSS 2.45 GB.

Tests: `PYTHONPATH=src:. pytest -q tests` (phase10 module: 6 tests).

## Outputs

- `MIXTURE_ORACLE.csv` — per-(selection,k,method,split) relative L2 mean/p50/p90/p99
- `EXPERT_FUNCTION_SIMILARITY.csv` — pairwise fingerprint cosines for selected experts
- `DICTIONARY_SELECTION.csv` — selection orderings with calibration-only statistics
- `PACKED_RATE_DISTORTION.csv` / `PHYSICAL_LAYOUT.json` — exact byte accounting
- `DATA_AUDIT.json` — hashes, split metadata, usage restrictions, runtime

## Interpretation rules

- All oracle coefficient methods (nnls/simplex/omp8/lstsq) are non-deployable per-token diagnostics.
- Selection uses calibration rows only; validation/test rows are evaluation-only.
- Frequency statistics use all calibration rows; output-dependent statistics use calibration probe rows only.
- Layer-10-only bounded slice; full-MoE coverage is BLOCKED by construction.
