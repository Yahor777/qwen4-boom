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

Large uncommitted input prerequisites for full regeneration:

- `data/phase5/ple_compensation/teacher_activations_s256_all.npz` (411,733,234 bytes in this run, SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`), produced by the Phase5 teacher-cache workflow;
- `data/phase6_random_rows.npz` (4,325,874 bytes in this run, SHA256 `f9eead65de9f75a1b2bb166b91f5e5a80be736fc51c92ec5b0a70fc974069b68`), produced by `experiments/phase6/ple_sensitive_coding/fetch_random_rows.py`.

They are intentionally not committed because of size/generated-artifact policy. The committed-artifact validator and tests do not require regenerating them; full numerical regeneration does.

Notes:

- GPU was not used in this phase.
- Full original BF16 PLE is absent on this VM; full-table byte totals are exact layout projections, not claims of existing full files.
- The bounded frequency-selected teacher rows are real model rows, but lossless-compression ratios can be optimistically biased; therefore `random_rows_lossless_audit.py` is the representative check.
- Validation usage statistics were not used to fit selectors, quotas, thresholds or codebooks in Phase12. Row-local encoding error is used only as encoder-side information about that row's own original values.
- `input_evidence/PR40_QUALITY_MATRIX.csv` is copied evidence from the parallel Phase11 working-model branch; it is not newly reproduced GPU measurement in this CPU phase.
