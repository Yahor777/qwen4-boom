# Phase13 Agent3 — reproduction

Все команды выполняются из корня `/home/ubuntu/repos/qwen4-boom`, branch `devin/phase13-ple`.

## Inputs

- teacher cache: `data/phase5/ple_compensation/teacher_activations_s256_all.npz`
  SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`
- corrected layer10 handoff archive SHA256 `89b11be54adbe472d56c0abf6d3f0cba92c89a85acd279a1ce69105355320e7e`, extracted to `data/phase13/layer10_handoff/`
- deterministic HYB centers: `results/phase13/ple_cp/cp_hyb_codebook.npz`, seed `20261211`

## Main experiments

```bash
export PYTHONPATH=experiments/phase13/ple_cp
python3 experiments/phase13/ple_cp/run_cp_pareto.py
python3 experiments/phase13/ple_cp/analyze_row_coverage.py
python3 experiments/phase13/ple_cp/run_metric_cp.py
python3 experiments/phase13/ple_cp/learned_decoder_screen.py
python3 experiments/phase13/ple_cp/compositional_memory_screen.py
python3 experiments/phase13/ple_cp/recovery_joint_screen.py
python3 experiments/phase13/ple_cp/recovery_learning_curve.py
python3 experiments/phase13/ple_cp/scale3_adaptation.py
python3 experiments/phase13/ple_cp/paired_significance.py
python3 experiments/phase13/ple_cp/build_cp_artifacts.py
python3 experiments/phase13/ple_cp/build_cps3_artifacts.py
python3 experiments/phase13/ple_cp/large_storage_lookup_benchmark.py
python3 experiments/phase13/ple_cp/large_storage_cps3_benchmark.py
python3 experiments/phase13/ple_cp/write_downstream_gpu_tasks.py

# build_cps3_artifacts.py must run after build_cp_artifacts.py because it replaces
# the compact-candidate section of PLE_CANDIDATE.json with CPS3.
```

Notes:

- `run_cp_pareto.py` uses cached `cp*_bf16_payload.npy` if present; delete those files for a full re-encode.
- Native CP1 encoding is slow: bounded43,024 rows take minutes; full-table projection is about12 days on8 VM cores.
- `large_storage_lookup_benchmark.py` temporarily writes multi-GB repeated-payload diagnostic files and deletes them. They are not semantic artifacts.

## Tests

```bash
PYTHONPATH=src:experiments/phase13/ple_cp:experiments/phase11/working_model_rc1 python3 -m pytest -q tests/test_phase13_ple_cp.py
python3 experiments/phase13/ple_cp/validate_phase13_results.py
```

## Outputs

Primary CSV/JSON outputs:

- `results/phase13/ple_cp/CP_TRELLIS_PARETO.csv`
- `results/phase13/ple_cp/CP_METRIC_TRELLIS_PARETO.csv`
- `results/phase13/ple_cp/LEARNED_DECODER_PARETO.csv`
- `results/phase13/ple_cp/CP_PAIRED_SIGNIFICANCE.csv`
- `results/phase13/ple_cp/ROW_COVERAGE.csv`
- `results/phase13/ple_cp/COMPOSITIONAL_MEMORY_PARETO.csv`
- `results/phase13/ple_cp/RECOVERY_LEARNING_CURVE.csv`
- `results/phase13/ple_cp/LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/CPS3_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/CPS3_ARTIFACT_AUDIT.json`
- `results/phase13/ple_cp/SCALE3_ADAPTATION_AUDIT.json` (если scale adaptation rerun)
- `results/phase13/ple_cp/LARGE_STORAGE_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/PLE_DOWNSTREAM.csv`
- `results/phase13/ple_cp/GPU_TASKS.json`
- `results/phase13/ple_cp/PLE_CANDIDATE.json`

Physical artifacts:

- primary compact transport stream `cp1p0_s3_bounded.cpenc13` SHA256 `795b2a25c1be54ab9da004f7919a08a2d45b2fbe66e1233b823d2af914bf187b`
- compact scale table `cp1p0_s3_scale_table.bin` SHA256 `fa53a01a8dba6cb91c53210944f42b2edd9708c2558268c545b46d34482eb33b`
- compact decoder `cp1p0_s3_mlp_denoiser.cpmlp13` SHA256 `3d3cc6f62ce4c51aa30dedd624d7b424014eb8c613f158be6a6dfc7240d2a61d`
- compact vectors `CPS3_TEST_VECTORS.npz` SHA256 `75bf5e78ea200e9538cf15d68d654583f88fd5fc123b33fd30cd80c844062193`
- fallback sparse `cp1p0_log8_bounded.plecp13` SHA256 `19fca64e3bece7f889e527f02bfd531e1b7d8e3a0c7ebbf9d94d50a3217cddc3`
- fallback decoder `cp1p0_mlp_denoiser.cpmlp13` SHA256 `33ed4e2ec8ebadcb0f60b1af463aa143f544cf064a7e8251fc544f5ecdf89e91`
- high-rate sparse `cp2p0_log8_bounded.plecp13` SHA256 `d2a941c42894b53822ae2772792a5c20de7cf3f4bc84850c0e06021685d45651`
- high-rate decoder `cp2p0_mlp_denoiser.cpmlp13` SHA256 `fb268ede87db38b3b5b5160564275998821df72dad40c48eb2eaa6f0138501ee`
- legacy vectors `CP_TRELLIS_TEST_VECTORS.npz` SHA256 `14c3f3f98f9c754312bf922b4a631dae2f3ffa98196d5e0affbbb6ded42e8a94`

## Runtime decode semantics

See `research/phase13/ple_cp/HANDOFF.md` sections2–5. The exact original row hash is mandatory. Primary production format is direct indexed grouped `PLE_CPS3_DIRECT`; legacy/reference `PLE_CP13_DIRECT` remains for CP1.5/CP2 and ablation. Bounded `.cpenc13`/`.plecp13` artifacts exist only because the semantic full table is unavailable on this VM.
