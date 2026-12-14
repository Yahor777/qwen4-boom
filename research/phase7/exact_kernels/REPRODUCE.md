# Phase 7 reproduction

## Scope

CPU-only kernel measurements were run on this VM: `Intel(R) Xeon(R) Processor`, 8 vCPU, AVX2+FMA, no AVX-512, no GPU. They are **not** Ryzen 5 5600 measurements and **not** RX570/Vulkan measurements.

The benchmark matrices are synthetic controls generated with the PR #17 measured weighted zero fraction `0.8752225575347742` and balanced nonzero assignments. The matrix seed is `1234567` and the activation seed is `991`, both fixed in `qmoe_kernel_benchmark.cpp`. They are not extracted Qwen expert weights. For the reported `512x2048` seed the compressed payload is about 0.776 bits/param before overhead and 0.828 bits/param including amortized overhead, below the PR #17 measured total rate 0.907429 bits/param; timing is therefore a control measurement, not a real-weight distribution measurement. The compressed format implementation follows the PR #17 static QMoE dictionary construction and greedy longest-prefix pair coding.

## Build on Linux

```bash
g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 \
  experiments/phase7/exact_kernels/qmoe_kernel_benchmark.cpp \
  -o /tmp/qmoe_kernel_benchmark
```

## Build on Windows/MSYS2 for local Ryzen measurement

No automatic dependency installation is performed. If MSYS2 MinGW64 is already installed:

```powershell
C:\msys64\msys2_shell.cmd -mingw64 -here -no-cd -c "g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 experiments/phase7/exact_kernels/qmoe_kernel_benchmark.cpp -o qmoe_kernel_benchmark.exe"
```

Run from the repository root:

```powershell
.\qmoe_kernel_benchmark.exe 512 2048 100 KERNEL_BENCHMARK.local.csv
```

Optional shape/iteration override:

```bash
/tmp/qmoe_kernel_benchmark <rows> <cols> <iterations> <output.csv>
```

The benchmark also writes `<output.csv>.meta.json` with measurement provenance. Copy the CSV and this sidecar together; `build_phase7_outputs.py` refuses to infer hardware if the sidecar is missing. On Windows, prefer an explicit CPU label because `PROCESSOR_IDENTIFIER` may be generic:

```powershell
$env:PHASE7_HARDWARE="Ryzen 5 5600, 6 cores, AVX2+FMA, no AVX-512"
```

Default Phase 7 measurement used in this report: three independent executions, aggregated cell-by-cell to reduce shared-VM interference:

```bash
for i in 1 2 3; do
  /tmp/qmoe_kernel_benchmark 512 2048 100 /tmp/qmoe_run${i}.csv
done
python3 experiments/phase7/exact_kernels/aggregate_kernel_benchmark_runs.py \
  results/phase7/exact_kernels/KERNEL_BENCHMARK.csv \
  /tmp/qmoe_run1.csv /tmp/qmoe_run2.csv /tmp/qmoe_run3.csv
```

A single local execution is still valid for target-hardware screening; write it to a separate CSV and keep its sidecar metadata.

`512x2048` is one representative expert projection shape. Qwen expert projections have the same parameter count per projection after transposition, but the benchmark does not measure the down-projection shape separately.

## Fused F16 indexer reference tests

```bash
python3 experiments/phase7/exact_kernels/test_fused_f16_indexer.py
```

Output:

```text
results/phase7/exact_kernels/FUSED_INDEXER_TESTS.json
```

These tests prove the finite-value conversion invariant `F16 -> F32 -> F16` bitwise and compare independent deterministic reference top-k implementations for ties, masks, near-equal scores and boundary sizes. They do not execute Vulkan and do not prove RX570 kernel behavior.

## Derived budgets

```bash
python3 experiments/phase7/exact_kernels/build_phase7_outputs.py
cp results/phase7/exact_kernels/KERNEL_BENCHMARK.csv \
   results/phase7/exact_kernels/CACHE_BUDGET.csv \
   results/phase7/exact_kernels/RUNTIME_COMPONENTS.json \
   research/phase7/exact_kernels/
```

## Tests

```bash
python3 -m pytest experiments/phase7/exact_kernels/test_phase7_outputs.py -q
```

Measured in this session: `3 passed`.

## CSV/JSON meanings

- `physical_bytes`: exact benchmark input bytes for one matrix, including row scales; for QMoE it also includes an amortized shared dictionary/header share `(512*1024 + 4096)/(256*3)` bytes per projection.
- `logical_bytes_read`: analytical operand-load model, not hardware counter or cache-line traffic measurement. Scalar kernels charge activations only for nonzero weights; batch-1 AVX2 charges full columns because the implementation loads and masks them; batch-lane AVX2 skips zero columns. AVX2 row staging adds one row write plus one row read, never a full matrix. QMoE rows also charge one 8-byte dictionary-entry load per compressed code; entry length is embedded in bits 56..59 of the packed word.
- `numerical_error`: relative L2 against an FP64 reference for the same quantized weights.
- `peak_rss_bytes`: process-level peak RSS at the end of that benchmark measurement, not a per-kernel allocator counter; it is primarily a full-benchmark residency upper bound.
- `CACHE_BUDGET.csv` placement assumes the complete projected Phase 6 MTP multimodal artifact (`9,790,135,504` bytes) must be resident for performance. Placement rows reserve no memory for OS, runtime, allocator fragmentation, page tables or inference workspaces. This is a pessimistic residency assumption compared with lazy streaming, but streaming then becomes a disk/latency problem rather than free memory.
- `RUNTIME_COMPONENTS.json` multiplies one replicated representative projection time by expert projection counts. This is a bottleneck screen, not a production scheduler prediction.

## Target hardware status

RX570/Vulkan execution: **BLOCKED** on this VM because no GPU/Vulkan device exists. No RX570 throughput numbers in this Phase 7 report are measured; all RX570 bandwidth dependencies remain analytical PR20 sensitivity assumptions.
