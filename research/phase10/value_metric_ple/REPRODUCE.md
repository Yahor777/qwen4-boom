# Phase 10 — Reproduce

## Prerequisites

- Linux CPU-only environment; GPU is not required and was not used.
- Python dependencies already used by prior phases: NumPy, PyTorch CPU.
- Real bounded teacher cache from Phase5 at:
  `data/phase5/ple_compensation/teacher_activations_s256_all.npz`
- Optional PR34 compact capture for independent diagnostics at:
  `data/phase10/ple_independent_compact_capture.npz`

The teacher cache is ignored by git because of size. Do not substitute synthetic Gaussian inputs. If the PR34 capture is absent, all primary results still reproduce; only `PR34_INDEPENDENT_DIAGNOSTICS.csv` is skipped/regenerated differently.

## Command sequence

From the repository root:

```bash
python3 experiments/phase10/value_metric_ple/run_binary_metric_optimization.py
python3 experiments/phase10/value_metric_ple/encode_joint_discrete.py
python3 experiments/phase10/value_metric_ple/explore_metric_vector_codebooks.py
python3 experiments/phase10/value_metric_ple/analyze_cross_head.py
python3 experiments/phase10/value_metric_ple/analyze_vector_convergence.py
python3 experiments/phase10/value_metric_ple/evaluate_functional.py
python3 experiments/phase10/value_metric_ple/export_agent4_vectors.py
python3 experiments/phase10/value_metric_ple/validate_phase10_results.py
```

Typical CPU wall time in this session was under five minutes total after teacher cache/weights were present. The exact optimizer uses deterministic initialization and deterministic serial row order.

## Copy regenerated reports into research deliverables

The scripts write canonical regenerated outputs under `results/phase10/value_metric_ple/`. The committed research copies were produced with:

```bash
cp results/phase10/value_metric_ple/BINARY_METRIC_OPTIMIZATION.csv \
   results/phase10/value_metric_ple/SCALE_CODEBOOK_OPTIMA.csv \
   results/phase10/value_metric_ple/METRIC_VECTOR_CODEBOOKS.csv \
   results/phase10/value_metric_ple/CROSS_HEAD_ERROR_DECOMPOSITION.csv \
   results/phase10/value_metric_ple/CROSS_HEAD_COORDINATION_ORACLE.csv \
   results/phase10/value_metric_ple/VECTOR_CONVERGENCE_DIAGNOSTIC.csv \
   results/phase10/value_metric_ple/VALUE_FUNCTIONAL_PARETO.csv \
   results/phase10/value_metric_ple/PR34_INDEPENDENT_DIAGNOSTICS.csv \
   results/phase10/value_metric_ple/JOINT_DISCRETE_ROW_METRICS.csv \
   results/phase10/value_metric_ple/PHYSICAL_LAYOUT.json \
   results/phase10/value_metric_ple/EXACT_CODEC_TEST_VECTORS.npz \
   results/phase10/value_metric_ple/EXACT_CODEC_TEST_VECTORS.sha256.json \
   results/phase10/value_metric_ple/BINARY_OPTIMIZATION_AUDIT.json \
   results/phase10/value_metric_ple/METRIC_VECTOR_AUDIT.json \
   research/phase10/value_metric_ple/
```

Large full-row intermediate encoding states (`BINARY_CODES.npz`, `JOINT_DISCRETE_CODES.npz`, `METRIC_VECTOR_CODEC_STATE.npz`) are deterministic regeneration intermediates, not required committed deliverables. The committed exact test-vector artifact contains the shared codebooks and representative encoded rows needed for bitwise decode verification.

## Exactness checks

The binary optimizer writes `BINARY_OPTIMIZATION_AUDIT.json` with:

- brute-force verification of analytic coordinate updates;
- duplicate row consistency;
- packing semantics;
- winner/flips by initialization;
- explicit local-optimality warning.

`validate_phase10_results.py` automatically validates regenerated `results/phase10/value_metric_ple/` outputs when that directory exists and fails on a partial regeneration; in a clean committed checkout without regenerated results it validates committed research artifacts. The trusted PR34 capture is loaded only after pinning its SHA256 because its object-dtype domain array requires pickle. It independently checks:

- required deliverables;
- physical byte arithmetic;
- exact vector decode roundtrip for binary/joint/PVQ payloads;
- key numerical gate comparisons;
- cross-head coordination oracle;
- absence of downstream KLD/quality-GO claims.

Expected test-vector SHA256 in this commit:

`9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088`

## Validation-policy invariant

Validation/test data are evaluation-only. They must not be used for:

- kmeans/codebook training;
- scale-codebook fitting;
- coordinate-descent initialization tuning;
- λ selection;
- threshold/selector fitting;
- row frequency allocation.

Encoding a row from its own original value is allowed. All validation usage statistics are diagnostic strata only.
