# DECISION: dense/head execution cost dominates single-token latency

## Статус

**FAIL_CURRENT_ARCHITECTURE_FOR_100_TOKS_SINGLE_REQUEST_ON_T4-LIKE KERNEL PATH / CLOUD DIAGNOSTIC ONLY**. Даже без disk streaming, attention state logic, PLE upper terms, CPU work и без стоимости routed experts сумма measured dense/head matmul kernels уже **13.94 ms** за batch1 token scan на NVIDIA T4. Strict gate требует полный end-to-end <10 ms/token на RX570-class target. Поэтому текущий execution layout не может быть ускорен до цели только мелким tuning experts или cache policy.

## Что измерено

Для каждой dominant dense/head tensor shape реального q3d6 GGUF измерен отдельный `ggml_mul_mat` на CUDA/T4, затем median latency умножена на measured/static count этих matmuls в одном full target scan. Все веса synthetic, резидентны в VRAM; disk/PCIe/cache не входят. Это execution-cost diagnostic, не model quality run и не RX570 evidence.

Dominant exact shapes/counts взяты из реального checkpoint `803e227f...`: qkv_gate Q4_K `2048x12288` x30, output head Q5_K `2048x248320` x1, attention/ssm projections Q6_K, hc/shared/router projections и мелкие operators. Raw data: `t4_cuda_dense_shapes_warm.jsonl`; aggregate: `summary.json`.

## Суммарная measured cost

| activation rows/scan | dense+head kernels ms | ratio batch1 | + q3_K expert MMID ms | total scan ratio |
|---:|---:|---:|---:|---:|
| 1 | 13.939 | 1.000 | +7.96 = **21.90** | 1.000 |
| 2 | 16.614 | 1.192 | +12.36 = **28.97** | 1.323 |
| 4 | 24.012 | 1.723 | +23.78 = **47.79** | 2.182 |
| 8 | 33.701 | 2.418 | +32.15 = **65.85** | 3.007 |

PLE key/value upper terms добавляют только ~0.20/0.23/0.41/0.83 ms для batch1/2/4/8; они не меняют вывод.

## Component cost batch1

| component | count/scan | ms/scan |
|---|---:|---:|
| output head Q5_K | 1 | 2.34 |
| qkv_gate Q4_K | 30 | 2.74 |
| proj/ssm/attn output Q6_K | 40 | 1.90 |
| hc_up Q6_K | 80 | 2.79 |
| hc_down_inject Q8_0 | 80 | 1.08 |
| attn_q Q6_K | 10 | 0.71 |
| shared expert Q5_K | 120 total mats | 1.22 |
| router F32 | 40 | 0.50 |
| остальное measured small/attention/indexer | - | ~0.6 |

## Интерпретация

1. **Output head важен, но не является единственной стеной.** Даже полное бесплатное удаление output head оставило бы ~11.6ms dense trunk на batch1 и ~19.6ms с q3 experts на T4.
2. **Dense weights переиспользуются между rows лучше experts.** Dense batch4 cost ratio только 1.72, тогда как q3 expert MMID ratio 2.99. Это объясняет, почему verification cost растет, но не линейно по batch.
3. **Current q3 experts и dense trunk оба требуют kernel/layout работы.** Нет отдельного маленького bottleneck, который можно оптимизировать и получить order-of-magnitude.
4. Optimistic memory-bound lower bound всё равно не дает комфортного запаса: dense+output logical traffic около 1.7GB/token. На RX570 224GB/s это уже ~7.6ms при идеальной bandwidth, до experts (~1.9ms ideal), attention state, dequant inefficiency, CPU, PCIe/disk и concurrency. T4 measurements нельзя переносить на RX570, но они показывают, что текущие kernels еще хуже ideal.
5. MTP полезен как amortization mechanism только если acceptance высокая. Measured T4 scan ratios batch2/4/8 = 1.32/2.18/3.01 относительно batch1. Эти ratios hardware/layout-specific и должны заменить guesses в adaptive MTP cost model после реальной модели, а не использоваться как RX570 constants.

## Команды и hashes

Runner:

```bash
python3 results/boom_final/gpu_dense_execution/run_cuda_dense_microbench.py \
  --binary /home/ubuntu/boom-speed-artifacts/bench_cuda_packed_mm_warm \
  --out results/boom_final/gpu_dense_execution/t4_cuda_dense_shapes_warm.jsonl \
  --rounds 2
```

| artifact | sha256 |
|---|---|
| `run_cuda_dense_microbench.py` | `6ee4c505b0f464c4db0cb24fd456899fe2145435049cedda3460061e4bb08f69` |
| raw JSONL | `263937f537d08c9503f39ad7baf91ecdf4af0a4dc41cb820a92042713690ec8f` |
| modified `bench_cuda_packed_mm.cpp` | `31e66b5e84d4114d003e8b41812397ff7819bb91a46efb5ac8901d65795916b6` |
| binary | `3c24a4e336d088aab8451189188db53f7fd65ffeed2c9029ea1d856149917106` |

## Ограничения

- Synthetic random quantized weights; некоторые outputs nonfinite, потому что scales random. Timing kernels valid as shape/type dispatch evidence, но это не numerical correctness experiment.
- Separate matmul graph не учитывает fusion/overlap и может отличаться от real llama graph. Он также исключает SSD streaming, PLE runtime details, sparse attention indexing/state recurrence, softmax, KV, embeddings, CPU scheduler and host-device synchronization.
- VRAM-resident T4 measurement. Не Polaris/RX570 и не proof of real end-to-end latency.
- `count_per_scan` — static exact tensor-shape accounting. Некоторые BF16/PLE/indexer operations могут быть частично skip/reused в optimized runtime; они в любом случае малы относительно dominant dense terms.

## Решение

**Текущая full-model execution architecture не имеет credible path к 100 tok/s через small kernel tuning.** Следующие проверяемые направления должны одновременно уменьшать active bytes/compute:

1. exact output-head screening/verified reduced candidate computation;
2. reduction/repacking high-cost hc/qkv/proj dense matmuls, а не только expert cache;
3. natural-route adaptive width/sparse expert execution по contract Devin2;
4. batch-invariant fast kernels должны оцениваться против measured dense+expert scan ratios, а не только microbenchmark одного tensor.
