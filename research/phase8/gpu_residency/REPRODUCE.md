# Phase 8 reproduction guide

## Scope

This phase does not download Qwen checkpoints and does not execute GPU work on the VM. It combines:

- exact byte/FLOP accounting for reduced-width q4-style experts;
- measured synthetic CPU controls on the VM;
- analytical RX570 bandwidth/placement models;
- compile-validated standalone Vulkan shader sources for target-machine measurement.

## Build the CSV/JSON deliverables


`WIDTH_RUNTIME.csv` distinguishes the custom minimal width-adaptive layout from stock-uniform zero-padded GGUF-compatible layout. Default complete totals apply the reduced width uniformly to main and MTP routed experts; `original_mtp_*` columns keep the conservative main-only narrowing counterfactual. The placement model uses the custom minimal layout because stock width112/144 has no independent storage advantage: they physically become width128/160 unless format, graph, metadata, and kernels are changed.

```bash
python3 experiments/phase8/gpu_residency/build_phase8_outputs.py
```

Outputs are written to both `results/phase8/gpu_residency/` and `research/phase8/gpu_residency/`:

- `WIDTH_RUNTIME.csv`
- `PLACEMENT_PARETO.csv`
- `SPECULATION_BREAK_EVEN.csv`
- `MEMORY_RESIDENCY.json`
- `INT4_CPU_BENCHMARK.csv`

## Rebuild the VM CPU control

```bash
g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 \
  experiments/phase8/gpu_residency/int4_cpu_benchmark.cpp \
  -o /tmp/int4_cpu_benchmark

for w in 96 112 128 144 256 512; do
  /tmp/int4_cpu_benchmark "$w" 30 "/tmp/int4_w${w}.csv" >/dev/null
done

awk -F, 'NR==1 || $1!="kernel_id"' \
  /tmp/int4_w96.csv /tmp/int4_w112.csv /tmp/int4_w128.csv /tmp/int4_w144.csv /tmp/int4_w256.csv /tmp/int4_w512.csv \
  > results/phase8/gpu_residency/INT4_CPU_BENCHMARK.csv

python3 experiments/phase8/gpu_residency/build_phase8_outputs.py
```

The generated matrices are deterministic synthetic controls with random nibble values. They are not model weights. The benchmark implements the actual q4_0 low/high-nibble layout but does not use llama.cpp's production SIMD kernels.

## Validate generated artifacts

```bash
python3 -m pytest -q experiments/phase8/gpu_residency/test_phase8_outputs.py
```

Expected current result: `5 passed`.

## Compile shaders on a machine with glslangValidator

```bash
glslangValidator -V experiments/phase8/gpu_residency/vulkan/int4_routed_matvec.comp -o int4_routed_matvec.spv
glslangValidator -V experiments/phase8/gpu_residency/vulkan/qsa_f16_indexer.comp -o qsa_f16_indexer.spv
```

Both shaders compile with glslangValidator 11.8.0 in this session. That is compile evidence only.

## Build and run locally on RX570

Use PowerShell 7:

```powershell
cd experiments/phase8/gpu_residency
./LOCAL_MICROBENCH.ps1
```

Requirements on the target machine:

- CMake;
- a C++17 compiler;
- Vulkan SDK/headers and loader;
- glslangValidator;
- PowerShell 7.

The script downloads no model files and no external dependencies. It writes `local-results/INT4_CPU_LOCAL.csv` and, if Vulkan execution succeeds, `local-results/VULKAN_PHASE8_LOCAL.csv`.

If device creation, shader module creation, feature enablement, or dispatch fails on RX570/gfx803, preserve the stderr and report the result as **BLOCKED**. Do not substitute CPU or llvmpipe results for RX570 measurements.


The int4 Vulkan mode replicates 64 routed expert matrices so narrow widths expose enough GPU parallelism. It measures synthetic weight streaming/compute, not a production llama.cpp `mul_mat_id` kernel. The QSA shader uses the production-like BK64/BT8 tiling shape but omits mask traffic; treat it as a focused F16 indexer control rather than a complete attention implementation.

## Target-machine interpretation rules

1. Record GPU name, driver version, Vulkan version, CPU model, RAM, OS, and power mode.
2. Verify the selected device is RX570/gfx803, not llvmpipe or another adapter.
3. Compare Vulkan int4 output numerically against the CPU reference before using timings.
4. Separate cold-cache and warm-cache runs.
5. Do not compare these small matrices directly to end-to-end tokens/s without the placement model in `build_phase8_outputs.py`.

## Evidence labels used in this phase

- **MEASURED_VM_CONTROL:** CPU timings produced on this VM using synthetic q4 matrices.
- **COMPILE_VALIDATED:** shader sources compiled by glslangValidator; no runtime execution.
- **ANALYTICAL:** exact arithmetic or bandwidth-bound projections using explicit constants.
- **PROJECTED_INTERPOLATED_VM_CONTROL:** reserved for any width missing a direct control; the committed controls measure all six requested widths.
- **BLOCKED:** RX570/Vulkan runtime execution, production llama.cpp validation, acceptance rates, routing reuse, and quality evaluation.
