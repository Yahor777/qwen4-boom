# Phase 9 — Reproduce

CPU-only. Не скачивать полный BF16 checkpoint. Требуются уже существующие local artifacts:

- `data/phase5/ple_compensation/teacher_activations_s256_all.npz`
- `results/phase7/ple_variable_rate/ROW_STATS.npz`
- `results/phase8/ple_deployment/{HANDOFF_SOURCE_ROWS,CALIBRATION_COUNTS,RUNTIME_GRAM_BLOCKS}.npz`
- bounded cached PLE projection tensors from Phase5 HF cache

Команды из repository root:

```bash
python3 experiments/phase9/context_gated_ple/analyze_operator_structure.py
python3 experiments/phase9/context_gated_ple/run_component_ablations.py
python3 experiments/phase9/context_gated_ple/analyze_gate_split.py
python3 experiments/phase9/context_gated_ple/analyze_key_value_allocation.py
python3 experiments/phase9/context_gated_ple/analyze_representation.py
python3 experiments/phase9/context_gated_ple/evaluate_compact_scale_mixed.py
python3 experiments/phase9/context_gated_ple/evaluate_robust_adaptation.py
python3 experiments/phase9/context_gated_ple/export_compact_runtime.py
python3 experiments/phase9/context_gated_ple/write_phase9_report.py
python3 experiments/phase9/context_gated_ple/validate_phase9_results.py
```

Expected runtime на текущей 8-core CPU VM: около 2 минут. GPU не используется.

Validation никогда не используется для fitting thresholds, scales, selectors или adapters. Validation occurrences участвуют только в diagnostic strata labels. Scale codebooks fitted on calibration chunks. Random-control hash depends only on row id.
