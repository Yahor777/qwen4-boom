# Phase13 Agent3 — reproduction

Все команды выполняются из корня `/home/ubuntu/repos/qwen4-boom`, branch `devin/phase13-ple`.

## Inputs

- teacher cache: `data/phase5/ple_compensation/teacher_activations_s256_all.npz`
  SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`
- corrected layer10 handoff archive SHA256 `89b11be54adbe472d56c0abf6d3f0cba92c89a85acd279a1ce69105355320e7e`, extracted to `data/phase13/layer10_handoff/`
- deterministic HYB centers: `results/phase13/ple_cp/cp_hyb_codebook.npz`, seed `20261211` (fallback committed artifact `research/phase13/ple_cp/cp_hyb_codebook.npz`)
- canonical full PLE GGUF input, if full-table encoding is reproduced: `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
  - size `40,960,917,696` bytes
  - SHA256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`
  - tensor `per_layer_token_embd.weight`, BF16 rows start at byte offset192 and have256-byte stride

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
python3 experiments/phase13/ple_cp/functional_decoder_screen.py
python3 experiments/phase13/ple_cp/build_cp_artifacts.py
python3 experiments/phase13/ple_cp/build_cps3_artifacts.py
python3 experiments/phase13/ple_cp/exception_memory_screen.py
python3 experiments/phase13/ple_cp/build_exception_artifacts.py
python3 experiments/phase13/ple_cp/paired_significance.py
python3 experiments/phase13/ple_cp/large_storage_lookup_benchmark.py
python3 experiments/phase13/ple_cp/large_storage_cps3_benchmark.py
python3 experiments/phase13/ple_cp/write_downstream_gpu_tasks.py

# functional_decoder_screen.py must run after scale3_adaptation.py: it preserves
# coordinate-only weights as cp1p0_s3_coordinate_mlp_denoiser_weights.npz, then writes
# coordinate-warm exact-operator functional weights to the production
# cp1p0_s3_mlp_denoiser_weights.npz path.
# build_cps3_artifacts.py must run after build_cp_artifacts.py because it replaces
# the compact-candidate section of PLE_CANDIDATE.json with CPS3.
# exception_memory_screen.py must run after functional/build_cps3; build_exception_artifacts.py
# then verifies all exception rows against the pinned canonical GGUF, writes PLEEXC13,
# and promotes the hybrid fallback+exception candidate in PLE_CANDIDATE.json.
```

Notes:

- `run_cp_pareto.py` uses cached `cp*_bf16_payload.npy` if present; delete those files for a full re-encode.
- Optimized exact-output CP1 streaming encoding measured2135 rows/s on the first4096 canonical GGUF rows using8 VM cores; linear full-table projection is about21–24h, not a completed full-table measurement.
- `large_storage_lookup_benchmark.py` temporarily writes multi-GB repeated-payload diagnostic files and deletes them. They are not semantic artifacts.


## Full-table encoding command (preparation job, not run to completion here)

```bash
mkdir -p /home/ubuntu/models/qwen4-ista/ngram
curl -L --fail --retry 3 -C - \
  -o /home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf'

PYTHONPATH=experiments/phase13/ple_cp \
python3 experiments/phase13/ple_cp/streaming_cp_encoder.py \
  /home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  /path/to/cp1p0_s3_full.cpenc13 \
  --bits-per-value 1.0 --scale-format log8 \
  --scale3-table 29,32,33,34,35,36,39,44 \
  --input-offset 192 --chunk-rows 1024 --threads 8 \
  --checkpoint-dir /path/to/cp1p0_s3_full.checkpoints

# Optional Agent4-controlled GPU preparation backend after a small pilot:
# add `--backend torch --device cuda --torch-batch-rows 64` and omit/reduce `--threads`.
# CUDA throughput is NOT_MEASURED in this VM; the backend is exact dynamic programming
# and its CPU small-stream output is bitwise identical to the native encoder control.
```

Then run `cps3_format.build_cps3_direct_container` with the generated `CPS3E13` stream. The stream command was correctness-tested through `--max-rows` bounded runs plus simulated interruption/resume; full execution was not completed in this session. Checkpoint chunks are atomic and are retained only after interruption, so rerunning the same command can skip completed chunks.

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
- `results/phase13/ple_cp/SCALE3_ADAPTATION_AUDIT.json` (coordinate-only scale/MLP stage)
- `results/phase13/ple_cp/FUNCTIONAL_DECODER_SCREEN.csv`
- `results/phase13/ple_cp/FUNCTIONAL_DECODER_AUDIT.json`
- `results/phase13/ple_cp/LARGE_STORAGE_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/PLE_DOWNSTREAM.csv`
- `results/phase13/ple_cp/GPU_TASKS.json`
- `results/phase13/ple_cp/EXCEPTION_MEMORY_PARETO.csv`
- `results/phase13/ple_cp/EXCEPTION_ARTIFACT_AUDIT.json`
- `results/phase13/ple_cp/EXCEPTION_LOOKUP_BENCHMARK.csv`
- `results/phase13/ple_cp/PLE_CANDIDATE.json`

Physical artifacts:

- primary compact transport stream `cp1p0_s3_bounded.cpenc13` SHA256 `795b2a25c1be54ab9da004f7919a08a2d45b2fbe66e1233b823d2af914bf187b`
- compact scale table `cp1p0_s3_scale_table.bin` SHA256 `fa53a01a8dba6cb91c53210944f42b2edd9708c2558268c545b46d34482eb33b`
- compact decoder `cp1p0_s3_mlp_denoiser.cpmlp13` SHA256 `911489352fef77965a2697f527b13bb585b42b7f3054ac35b6b7be9ce7837405`
- coordinate-only ablation decoder `cp1p0_s3_coordinate_mlp_denoiser.cpmlp13` SHA256 `3d3cc6f62ce4c51aa30dedd624d7b424014eb8c613f158be6a6dfc7240d2a61d`
- compact vectors `CPS3_TEST_VECTORS.npz` SHA256 `77b994b9b83504e785ab0fed820948b4f1632d63f278a3576f3a62e42762a3fd`
- exact exception memory `cp1p0_s3_exact_exceptions.pleexc13` SHA256 `9ce711c35db1002c380f013691ebea1b7212ac7a1cdea68b4293591166e9545f` (22,614 rows, 5,883,736 bytes)
- exact exception vectors `EXCEPTION_TEST_VECTORS.npz` SHA256 `c3280ffb827d1df42f8cf60de7bba86a6d447d497b99ecab8c9118026f345ee5`
- fallback sparse `cp1p0_log8_bounded.plecp13` SHA256 `19fca64e3bece7f889e527f02bfd531e1b7d8e3a0c7ebbf9d94d50a3217cddc3`
- fallback decoder `cp1p0_mlp_denoiser.cpmlp13` SHA256 `33ed4e2ec8ebadcb0f60b1af463aa143f544cf064a7e8251fc544f5ecdf89e91`
- high-rate sparse `cp2p0_log8_bounded.plecp13` SHA256 `d2a941c42894b53822ae2772792a5c20de7cf3f4bc84850c0e06021685d45651`
- high-rate decoder `cp2p0_mlp_denoiser.cpmlp13` SHA256 `fb268ede87db38b3b5b5160564275998821df72dad40c48eb2eaa6f0138501ee`
- legacy vectors `CP_TRELLIS_TEST_VECTORS.npz` SHA256 `14c3f3f98f9c754312bf922b4a631dae2f3ffa98196d5e0affbbb6ded42e8a94`

## Runtime decode semantics

See `research/phase13/ple_cp/HANDOFF.md` sections2–5. The exact original row hash is mandatory. Primary production format is direct indexed grouped `PLE_CPS3_DIRECT`; legacy/reference `PLE_CP13_DIRECT` remains for CP1.5/CP2 and ablation. Bounded `.cpenc13`/`.plecp13` artifacts exist because semantic full-table encoding was not completed in this session; the canonical input table is now verified, but encoding remains a compute task.
