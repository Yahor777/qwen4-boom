# Phase 11 Reproduce

## Repository state

Base: `devin/phase10-dflash-integration` / `b270ced4fb55080fe356c7da1788303fb55fdfef`
Phase 11 runtime branch: `devin/phase11-runtime-integration`

No full BF16 checkpoint was downloaded. No GPU execution was performed on the VM. No model weights or large binary payload were committed.

## Regenerate contract/budget/manifest

From repository root:

```bash
python3 experiments/phase11/working_model_rc1/build_rc1_contract.py
```

Outputs:

```text
research/phase11/working_model_rc1/RC1_CONTRACT.json
research/phase11/working_model_rc1/GLOBAL_BUDGET.json
research/phase11/working_model_rc1/MANIFEST.json
```

## Run CPU/container/reference tests used on this VM

```bash
python3 -m pytest -q \
  runtime/rc1/tests \
  experiments/phase10/dflash_integration/test_exactness.py \
  experiments/phase10/dflash_integration/test_phase10_outputs.py \
  experiments/phase9/execution_breakthrough/test_phase9_outputs.py \
  experiments/phase11/working_model_rc1/test_phase11_kernels.py
```

Observed in this session: **35 passed**.

The kernel test compiles and runs `int4_q4p20_cpu_reference.cpp` when a C++ compiler is available and compiles all three `.comp` shaders when `glslangValidator` is available. It does not execute Vulkan on a GPU.

## Manual kernel validation observed on this VM

```bash
cmake -S experiments/phase11/working_model_rc1 -B /tmp/qwen4phase11-build
cmake --build /tmp/qwen4phase11-build -j4
/tmp/qwen4phase11-build/int4_q4p20_cpu_reference
```

Observed:

```text
PASS rows=1 cols=1 batch=1 maxabs=1.23691e-09
PASS rows=3 cols=17 batch=2 maxabs=3.4261e-07
PASS rows=5 cols=32 batch=8 maxabs=4.13696e-07
PASS rows=7 cols=511 batch=4 maxabs=1.00662e-05
PASS rows=4 cols=2048 batch=8 maxabs=6.70693e-05
```

Compile shaders manually:

```bash
glslangValidator -V --target-env vulkan1.1 \
  experiments/phase11/working_model_rc1/vulkan/int4_q4p20_tiled.comp \
  -o /tmp/int4_q4p20_tiled.spv

glslangValidator -V --target-env vulkan1.1 \
  experiments/phase11/working_model_rc1/vulkan/int4_q4p20_wave64_subgroup.comp \
  -o /tmp/int4_q4p20_wave64_subgroup.spv

glslangValidator -V --target-env vulkan1.1 \
  experiments/phase11/working_model_rc1/vulkan/int4_q4_0_tiled.comp \
  -o /tmp/int4_q4_0_tiled.spv
```

Observed: all three compile. SPIR-V files are build artifacts and are intentionally not committed.

Attempt Vulkan execution on VM:

```bash
/tmp/qwen4phase11-build/vulkan_int4_bench q4p20 /tmp/int4_q4p20_tiled.spv 64 512 2 2 512
```

Observed: `VULKAN_BENCH_BLOCKED`, because the VM has no usable Vulkan device/driver. This is not RX570 evidence.

## Validate streaming bundle format without model weights

```bash
python3 -m pytest -q runtime/rc1/tests/test_rc1_bundle.py runtime/rc1/tests/test_rc1_pipeline.py
```

The synthetic tiny files in tests exercise container format, slicing, hashes and fail-closed behavior only. They are not model weights.

## Windows target-machine validation

See `LOCAL_TEST.md`. Minimum sequence:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
.\runtime\rc1\LOCAL_MICROBENCH.ps1 -Iterations 20
.\run.ps1 -TargetModel <real-target-first-shard> -DraftModel <real-dflash2-draft>
.\benchmark.ps1 -TargetModel <real-target-first-shard> -DraftModel <real-dflash2-draft> -Runs 3
```

The scripts pin upstream PR33695 SHA `a659fb2e6456dc0390f723425e8516f10fdd5a1f` and verify known SHA256 values for reference GGUF files. Reference target is >10GB and therefore validates runtime integration only, not final RC1 size.
