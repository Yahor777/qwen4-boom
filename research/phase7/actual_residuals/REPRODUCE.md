# Phase 7 reproduction

## Scope

Commands reproduce the controlled surrogate measurements. They do not reproduce a full BF16 teacher because the full BF16 checkpoint was not downloaded. Large residual tensors are not committed; deterministic commands regenerate them if the prerequisite local artifacts exist.

## Prerequisites

- NVIDIA GPU used in the original run: Tesla T4, CUDA-capable PyTorch.
- Local llama.cpp checkout at base commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`.
- Core GGUF: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, sha256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`.
- BF16 PLE GGUF: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, sha256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`.
- Phase6 independent corpus: `results/phase6/downstream_aware/phase6_test_corpus.txt`, sha256 `42885551a27d598ef42b6f5791c3e180d7ae2d2a66847ad3db82eec32142891d`.
- Phase6 reference `/home/ubuntu/data/phase6_downstream/ref_l10.kld` and probe refs.
- Phase5 layer10 BF16 expert weights `/home/ubuntu/data/phase5_bf16_layer10` and Hessian cache `/home/ubuntu/data/phase5_hessian_cache`.
- Frozen adapters `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`, sha256 `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`.

## llama.cpp research harness

```bash
cd /home/ubuntu/repos/llama.cpp
git checkout 8b8662c3707ca0b23bfb8ff69096d34e089e8b3d
git apply /home/ubuntu/repos/qwen4-boom/experiments/phase7/actual_residuals/llama_cpp_research.patch
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-perplexity llama-imatrix -j8
```

Patch sha256: `1e419fffc4c7c01867828ba50e5da8ad04f02a9db749b477b2967a9590e1792f`.

## Priority 1: PLE validation

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 experiments/phase7/actual_residuals/export_adapter_uv.py
python3 experiments/phase7/actual_residuals/run_ple_validation.py --chunks 5 --budget-s 240
```

Expected adapter UV export sha256: `9056291ebb5a4b5bef6f499ea11a3af076d6d829bc35fd184d0ac9e0e439ec7b`.

## Priority 2: capture actual activations, compute residuals, replay

Activation capture command is embedded in the experiment workflow and uses the local `llama-imatrix` hook:

```bash
QWEN_ACT_DUMP_DIR=/home/ubuntu/data/phase7_actual/activation_dump_l10 \
QWEN_ACT_MAX_PER_TENSOR=4000 \
QWEN_ACT_NAME_FILTER='blk.10.ffn_gate_exps' \
/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-imatrix \
  -m /home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple /home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  -ngl 99 -cmoe -c 512 -t 4 -tb 4 --seed 20261209 \
  -f results/phase6/downstream_aware/phase6_test_corpus.txt --chunks 5
```

Then:

```bash
python3 experiments/phase7/actual_residuals/export_qmoe_residuals.py
python3 experiments/phase7/actual_residuals/run_residual_replay.py --chunks 5 --budget-s 240
python3 experiments/phase7/actual_residuals/capture_routing_indexer_changes.py
```

Expected actual residual sha256: `b1954a5830ed3b2c0a213716512f91f3e707a0d035b37afab7cd48595558736f`.

## Priority 3: direct rate-distortion candidates

```bash
python3 experiments/phase7/actual_residuals/export_direct_rate_residuals.py
python3 experiments/phase7/actual_residuals/run_residual_replay.py --chunks 5 --budget-s 240
```

The second command reuses already generated zero/actual/random token dumps and runs only missing direct-method arms. `--summarize-only` regenerates CSV summaries without new GPU work.

## Outputs

Compact committed outputs are under `results/phase7/actual_residuals/`:

- `PLE_VALIDATION.csv`
- `LAYER_RATE_DISTORTION.csv`
- `TOKENWISE_LOGITS_QUALITY.csv`
- `ROUTER_CHANGES.npz`
- `INDEXER_CHANGES.csv`
- `RESIDUAL_MANIFEST.json`
- `DIRECT_RATE_RESIDUAL_MANIFEST.json`
- `GPU_ENVIRONMENT.json`
- `DATA_AUDIT.json`

Large `.f32` residual tensors remain outside git by design.
