# Reproduce Phase12 integration artifacts

From repo root:

```bash
python3 experiments/phase12/integration/verify_remote_metadata.py
python3 experiments/phase12/integration/build_phase12_contract.py
python3 -m pytest -q experiments/phase12/integration/test_phase12_integration.py
```

Expected on the authoring VM: `6 passed` for the phase12 file alone; the broader phase9/phase10/phase11/phase12/runtime regression command used before commit reported `43 passed`.

Compile validation performed on the authoring VM with the generated upstream patch:

```bash
# clean checkout of llama.cpp at 39e0748777b8a47d1cf513f5f094fe7fc27f62df
git apply experiments/phase12/integration/patches/llama-master-39e074877-dflash2-backport.patch
cmake -S <patched-llama.cpp> -B <build> -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF
cmake --build <build> --parallel 4 --target llama-cli llama-server
```

Observed: build success; `llama-cli --version` reported commit `39e074877`. This validates compilation only.

Kernel compile validation:

```bash
cmake -S experiments/phase11/working_model_rc1 -B /tmp/phase12-kernel-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/phase12-kernel-build --parallel 4
glslangValidator -V --target-env vulkan1.1 experiments/phase9/execution_breakthrough/vulkan/int4_routed_matvec.comp -o /tmp/int4_routed_matvec.spv
glslangValidator -V --target-env vulkan1.1 experiments/phase11/working_model_rc1/vulkan/int4_q4_0_tiled.comp -o /tmp/int4_q4_0_tiled.spv
glslangValidator -V --target-env vulkan1.1 experiments/phase11/working_model_rc1/vulkan/int4_q4p20_tiled.comp -o /tmp/int4_q4p20_tiled.spv
glslangValidator -V --target-env vulkan1.1 experiments/phase11/working_model_rc1/vulkan/int4_q4p20_wave64_subgroup.comp -o /tmp/int4_q4p20_wave64_subgroup.spv
```

Observed: all compile. Vulkan device execution remains blocked on this VM.

Windows/RX570 reproduction steps are in `LOCAL_TEST.md`.
