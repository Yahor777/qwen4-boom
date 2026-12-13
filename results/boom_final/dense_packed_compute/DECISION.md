# DECISION: dense packed q4.5 batch-1 Vulkan microkernels

Статус: **INCONCLUSIVE, но с воспроизводимым PASS для узкой kernel hypothesis**.

Это extension к исходному `dense_packed_compute_summary.json` от 2026-12-13 08:06 UTC. Новый результат не является интеграцией в runtime, не является доказательством RX570 и не доказывает качество/существование student representation. Он отвечает только на вопрос: можно ли убрать большую часть ранее измеренного q4.5 Vulkan dequant/compute wall для batch-1 GEMV.

## Гипотеза

Предыдущие fp32 q4.5 kernels были медленнее memory-only scan controls не только из-за raw dequant arithmetic, а из-за сочетания:

1. dynamic `batch` loop с фиксированной верхней границей 4 даже при `batch=1`;
2. integer-to-float conversion через `float(int(...))`;
3. недостаточного parallelism и serial reduction для tall-skinny matrices.

Проверяемая формула для bit conversion:

```text
uintBitsToFloat(0x4B000000u + n) - 8388616.0 == n - 8.0,  n in [0,15]
```

Для этого диапазона преобразование точное: `0x4B000000u` кодирует `8388608.0`, а младшие mantissa bits целых `0..15` представимы точно в fp32. Поэтому kernel не использует approximate LUT.

## Реализация

Добавлены diagnostic shaders:

- `q45_gemv_vecfast_b1.comp`: batch-1 специализация исходного vectorized layout;
- `q45_gemv_vecfast_bit_b1.comp`: batch-1 + exact bit-magic integer conversion;
- `q45_gemv_split_b1.comp`: batch-1 split-reduction fallback без subgroup dependency;
- `q45_gemv_splitwarp_b1.comp`: batch-1 split-reduction с dynamic `gl_SubgroupSize` shuffle;
- compiled `.spv` artifacts и `run_q45_b1_optimization_matrix.py`.

Во всех batch-1 shaders исправлено ожидание shared activation vector через `barrier()` перед вычислением. Это correctness requirement, не optional optimization.

## Exact run

Harness build:

```bash
g++ -O3 -std=c++17 bench_q45_gemv_vulkan.cpp \
  -o /tmp/bench_q45_gemv_vulkan -lvulkan
```

Shader compile examples:

```bash
glslc -O -DLOCAL_SIZE=256 \
  -o q45_vecfast_bit_b1_256.spv q45_gemv_vecfast_bit_b1.comp
glslc -O --target-env=vulkan1.1 -DLOCAL_SIZE=256 -DSPLIT=32 \
  -o q45_splitwarp32_b1_256.spv q45_gemv_splitwarp_b1.comp
```

Matrix runner:

```bash
python3 run_q45_b1_optimization_matrix.py
```

Measured binary used in this artifact: `/tmp/bench_q45_gemv_vulkan`, sha256 `de2c8728108b3a336622c333bc5bfaca7b1b7b66f02de9b7f86ac984c54c3752`, size 41,200 bytes. Compiler: g++ 11.4.0. shaderc v2023.8. GPU/driver: Tesla T4, driver 580.196.07.

## Main measured matrix

Файл `q45_b1_optimization_matrix.jsonl` содержит primary repeated matrix. Iters были увеличены до 1000-3000 для устойчивости; output head использует 200 iterations из-за размера. Все числа ниже - best seconds harness / per isolated matrix, batch=1, reps=1, fp32 activations/output, random synthetic weights.

| shape | old dynamic us | new batch-1 bitmagic us | speedup | new effective packed GB/s | max spot rel err |
|---|---:|---:|---:|---:|---:|
| qkv_gate 2048x12288 | 136.336 | 74.721 | 1.824x | 189.449 | 3.77804e-07 |
| output_head 2048x248320 | 1900.818 | 1263.951 | 1.504x | 226.326 | 8.91943e-07 |
| attn_q 2048x8192 | 98.199 | 57.642 | 1.703x | 163.722 | 3.35724e-07 |
| hc_up 256x8192 | 12.062 | 6.506 | 1.854x | 181.304 | 2.91308e-07 |
| hc_downinject 8192x260 | 51.502 | 26.663 | 1.932x | 44.934 | 1.30139e-07 |
| router 2048x256 | 15.080 | 8.836 | 1.707x | 33.377 | 4.94699e-07 |
| ssm_out 4096x2048 | 81.341 | 61.917 | 1.314x | 76.208 | 3.66087e-07 |

Дополнительный exploratory файл `q45_b1_variant_exploratory_matrix.jsonl` содержит три варианта (`dynamic`, `b1_intcvt`, `b1_bitmagic`) на expert shapes. Он не является primary repeated evidence; там виден аномальный correctness row для old dynamic `ssm_out`, поэтому primary decision опирается на repeated final matrix выше.

`q45_split_width_exploratory_matrix.jsonl` содержит width sweep для split32/64/128/256. Split32 был лучшим из проверенных для `hc_down` и `router`; wider splits увеличивают parallelism, но serial/shared reduction cost перевешивает выигрыш в этой форме.

## Сравнение с memory-only scan roofline

Старые memory-only controls из `dense_packed_compute_matrix.jsonl`:

| shape | memory-only scan us | scan GB/s | new compute us | compute/scan time |
|---|---:|---:|---:|---:|
| qkv 2048x12288 | 59.451 | 238.107 | 74.721 | 1.257x |
| output head 2048x248320 | 1120.961 | 255.196 | 1263.951 | 1.128x |
| hc_down 8192x260 split32 | 7.175 | 166.971 | 26.663 | 3.717x |

Вывод: для больших output-rich matrices новые batch-1 kernels уже близки к memory-roofline. Для tall-skinny `hc_down`/`router` остается большой parallelism/reduction/launch overhead; они улучшены примерно вдвое, но не являются memory-bound.

## Naive dense-GEMV-only timing model

Это пересчет старого hypothetical model, а не production forecast. Используются те же instance counts и proxies, что в исходном summary:

| tensor group | instances/token | new us/matrix | total ms/token |
|---|---:|---:|---:|
| attn_qkv_gate | 30 | 74.721 | 2.24163 |
| attn_q | 10 | 57.642 | 0.57642 |
| ssm_out | 30 | 61.917 | 1.85751 |
| attn_output shape proxy | 10 | 61.917 | 0.61917 |
| hc_up pair | 80 | 6.506 | 0.52048 |
| hc_downinject pair | 80 | 26.663 | 2.13304 |
| output_head | 1 | 1263.951 | 1.26395 |
| router | 40 | 8.836 | 0.35344 |
| **total** |  |  | **9.565641** |

Naive kernel-only ceiling: `1000 / 9.565641 = 104.54 tok/s`.

Byte ledger этой hypothetical dense q4.5 модели:

| tensor group | scanned bytes/token |
|---|---:|
| attn_qkv_gate | 424,673,280 |
| attn_q | 94,371,840 |
| ssm_out | 141,557,760 |
| attn_output proxy | 47,185,920 |
| hc_up pair | 94,371,840 |
| hc_downinject pair | 95,846,400 |
| output_head | 286,064,640 |
| router | 11,796,480 |
| **total** | **1,195,868,160 B = 1.113739 GiB/token** |

Effective aggregate в этой arithmetic model: около 125.0 GB/s.

Это число **не означает** достижение 100 tok/s. В модель не входят attention/Gated DeltaNet state math, norms, nonlinear router logic, PLE/indexer, MoE expert/shared-expert bank, kernel dependency bubbles, command submission/synchronization, sampling, cold-cache behavior, owner CPU/RAM/VRAM/I/O limits и quality/student training. Small-matrix repeated measurements also may use L2, despite long iteration counts. Поэтому 104.54 tok/s является только naive kernel-only ceiling, не strict upper bound и не production estimate.

## Resource/utilization evidence

`q45_b1_optimization_utilization.jsonl`: 156 samples at 200 ms cadence during final matrix.

- nonzero GPU utilization samples: 69/156;
- max GPU utilization: 100%;
- mean nonzero GPU utilization: 46.10%;
- max memory-controller utilization: 100%;
- mean nonzero memory-controller utilization: 38.28%;
- max power: 72.79 W;
- max memory used: 499 MiB.

Sampling spans process startup, shader/buffer setup and short kernel bursts; utilization is evidence of real GPU execution, not a steady-state efficiency claim.

## Correctness boundary

- fp32 spot checks in final matrix are small-error correctness checks only, generally `1e-7..5e-7` relative in the table above.
- Grouped reductions/reordered scaling are not bitwise equal to a CPU reference or production GGUF kernels.
- No sampler seeds, rollback, recurrent-state correctness, exact greedy production logits, quality eval or long-context validation was run.
- The q4.5 formats here are synthetic research layouts, not current production GGUF tensor formats.
- `q45_gemv_splitwarp_b1.comp` uses Vulkan subgroup shuffle. `gl_SubgroupSize` is dynamic in source, but Polaris gfx803 support/performance still must be verified on target. `q45_gemv_split_b1.comp` is the no-subgroup fallback and measured similarly on T4 for split32 cases.

## Decision

**PASS (narrow kernel hypothesis):** batch-1 specialization plus exact bit-magic conversion removes a substantial part of the previous q4.5 dequant/compute overhead. Large matrices approach the measured memory-only scan roofline. Tall-skinny matrices improve by about 1.7-1.9x but remain far from roofline.

**INCONCLUSIVE (system objective):** this does not establish a viable student representation, production integration, RX570 performance, quality, or 100 accepted output tok/s. The dense kernel wall is no longer the sole obvious blocker for large matrices; the next bottleneck is representation/bytes and dependency-aware fusion/placement of small matrices plus expert/state costs.

**No canonical integration recommended yet.** Useful next bounded work is a representation/layout design that preserves these access patterns, then exact quality training/evaluation and a fused/dependency-aware prototype. Do not enable anything in canonical launch based on this artifact.
