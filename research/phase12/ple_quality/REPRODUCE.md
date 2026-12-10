# Phase 12 — REPRODUCE

CPU-only reproduction from the repository root:

```bash
export PYTHONPATH=experiments/phase12/ple_quality:experiments/phase11/working_model_rc1:experiments/phase10/value_metric_ple:experiments/phase9/context_gated_ple:experiments/phase8/ple_deployment:experiments
python3 experiments/phase12/ple_quality/build_quality_curve.py
python3 experiments/phase12/ple_quality/lossless_compression_audit.py
python3 experiments/phase12/ple_quality/random_rows_lossless_audit.py
python3 experiments/phase12/ple_quality/lookup_benchmark.py
python3 experiments/phase12/ple_quality/adaptive_row_screen.py
python3 experiments/phase12/ple_quality/adaptive_multilevel_screen.py
python3 experiments/phase12/ple_quality/build_control_test_vectors.py
python3 experiments/phase12/ple_quality/write_phase12_outputs.py
python3 experiments/phase12/ple_quality/validate_phase12_results.py
```

Notes:

- GPU was not used in this phase.
- Full original BF16 PLE is absent on this VM; full-table byte totals are exact layout projections, not claims of existing full files.
- The bounded frequency-selected teacher rows are real model rows, but lossless-compression ratios can be optimistically biased; therefore `random_rows_lossless_audit.py` is the representative check.
- Validation usage statistics were not used to fit selectors, quotas, thresholds or codebooks in Phase12. Row-local encoding error is used only as encoder-side information about that row's own original values.
- `input_evidence/PR40_QUALITY_MATRIX.csv` is copied evidence from the parallel Phase11 working-model branch; it is not newly reproduced GPU measurement in this CPU phase.
