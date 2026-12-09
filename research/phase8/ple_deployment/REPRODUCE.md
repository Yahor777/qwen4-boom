# Phase 8 reproduction

CPU-only; no GPU; no full checkpoint download. Working directory: repository root.

```bash
python3 experiments/phase8/ple_deployment/export_runtime_handoff.py
python3 experiments/phase8/ple_deployment/analyze_global_allocation.py
python3 experiments/phase8/ple_deployment/evaluate_external_formats.py
python3 experiments/phase8/ple_deployment/analyze_multirate_extension.py
python3 experiments/phase8/ple_deployment/write_phase8_report.py
python3 experiments/phase8/ple_deployment/validate_phase8_results.py
PYTHONPATH=src python3 -m pytest -q tests
```


`BOUNDARY_ROWS.npz` and `HANDOFF_SOURCE_ROWS.npz` are committed and normally do not need regeneration.  To regenerate boundary rows from the pinned model revision using three small HTTP range reads (not a checkpoint download), run `python3 experiments/phase8/ple_deployment/fetch_boundary_rows.py`.  One-time regeneration of the compact source rows requires the optional local teacher/random artifacts and uses `python3 experiments/phase8/ple_deployment/export_handoff_source.py`.

Runtime-vector regeneration needs only committed compact inputs plus Phase7 stats:

- `results/phase8/ple_deployment/HANDOFF_SOURCE_ROWS.npz`
- `results/phase8/ple_deployment/BOUNDARY_ROWS.npz`
- `results/phase7/ple_variable_rate/ROW_STATS.npz`
- `results/phase7/ple_variable_rate/GRAM_BLOCKS.npz`
- `results/phase7/ple_variable_rate/ALLOCATION_TRACE.csv`

Global/external/multirate analysis regeneration additionally uses inherited local artifacts `data/phase6_random_rows.npz`, `data/phase5/ple_compensation/teacher_activations_s256_all.npz`, `PLE_RATE_DISTORTION.csv` and `DOMAIN_RESULTS.csv`; those analyses are already committed as CSV/JSON outputs and are not needed by the GPU runtime hook. The optional random rows can be deterministically regenerated with `python3 experiments/phase6/ple_sensitive_coding/fetch_random_rows.py` using small HTTP Range reads, not a full checkpoint download.

External format reference: `synchopate/llama-modchip` commit `8fbf10c`, `patches/llama-modchip-v4.1.0.patch`; pinned upstream llama.cpp `017c3a785bf2118947b3593f5f7696d4225f0306`. Their published PPL/MMLU are not used as measurements here.

Artifact hashes are recorded in `PLE_RUNTIME_SPEC.md`; validation writes `PHASE8_AUDIT.json`. The runtime-vector audit is self-contained from committed artifacts. If optional local `data/phase6_random_rows.npz` is present, validation additionally checks exact canonical-vs-legacy semantics on all 16,384 stratified rows.
