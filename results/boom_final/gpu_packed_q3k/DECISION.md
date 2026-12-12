# DECISION: direct packed Q3_K MoE execution on cloud T4

## Статус

**FAIL_AS_ORDER_OF_MAGNITUDE_BREAKTHROUGH / INCONCLUSIVE_FOR_SMALL_OPTIMIZATION**. Измерен realistic `ggml_mul_mat_id` direct packed execution на NVIDIA T4 для q3_K/q4_K/q6_K/q8_0. Прямой q3_K kernel не является memory-bandwidth-bound и не дает ожидаемого преимущества от меньшего размера весов: q4_K обычно быстрее или сопоставим, несмотря на больший объем packed bytes. Batch8 дает некоторый throughput improvement per candidate slot, но scan latency растет почти пропорционально числу verification rows; нет order-of-magnitude improvement. Это cloud T4 evidence, не RX570 result.

## Correctness control

`test-backend-ops test -b CUDA0 -o MUL_MAT_ID -p q3_K` прошел **13/13** против CPU reference comparator. `skip=1` cases помечены `not supported [CUDA0]` upstream harness и не считаются failure. Log: `test_backend_ops_mul_mat_id_q3k_cuda0.log`.

Это operator correctness control. Synthetic timing harness использует random quantized weights и не является model-quality test; output FNV stable across repeat rounds, а q3 rows finite. Для q4/q6/q8 random scale bytes могут давать non-finite values, поэтому эти rows используются только как timing comparison, не numerical quality evidence.

## Benchmark contract

- Real op: `ggml_mul_mat_id`, not separate unfused matmul.
- Shapes:
  - gate/up fused shape per expert: `k=2048, m=1024` => 901120 bytes/expert q3_K
  - down shape per expert: `k=512, m=2048` => 450560 bytes/expert q3_K
- `n_mats=256`, `n_used=8`, batch rows 1/2/4/8.
- Deterministic overlapping expert IDs reproduce measured-style route overlap. Unique expert counts/layer: 8/13/20/32 for batch1/2/4/8.
- 100 measured iterations, 200 warmup iterations, two interleaved rounds for every type/shape/batch.
- Exact command:

```bash
python3 results/boom_final/gpu_packed_q3k/run_cuda_mmid_microbench.py \
  --binary /home/ubuntu/boom-speed-artifacts/bench_cuda_packed_mmid \
  --out results/boom_final/gpu_packed_q3k/t4_cuda_mmid_overlap_warm200.jsonl \
  --rounds 2 --iters 100 --batches 1,2,4,8 --warmup 200
```

## Measured latency

Median CUDA graph scan time, gate/up plus down, per expert layer. The `40-layer` column is a simple multiplication for all 40 qwen4exp MoE layers; it excludes attention, dense tensors, PLE, host/device transfer and CPU work.

| type | batch | unique experts | us/layer median | ms/40 layers | scan cost ratio vs batch1 |
|---|---:|---:|---:|---:|---:|
| q3_K | 1 | 8  | 199.0 | 7.96  | 1.00 |
| q3_K | 2 | 13 | 308.9 | 12.36 | 1.55 |
| q3_K | 4 | 20 | 594.5 | 23.78 | 2.99 |
| q3_K | 8 | 32 | 803.6 | 32.15 | 4.04 |
| q4_K | 1 | 8  | 131.7 | 5.27  | 1.00 |
| q4_K | 2 | 13 | 212.6 | 8.50  | 1.61 |
| q4_K | 4 | 20 | 339.1 | 13.56 | 2.58 |
| q4_K | 8 | 32 | 602.1 | 24.09 | 4.57 |
| q6_K | 1 | 8  | 192.5 | 7.70  | 1.00 |
| q6_K | 2 | 13 | 310.9 | 12.43 | 1.61 |
| q6_K | 4 | 20 | 544.8 | 21.79 | 2.83 |
| q6_K | 8 | 32 | 1009.7| 40.39 | 5.25 |
| q8_0 | 1 | 8  | 199.6 | 7.99  | 1.00 |
| q8_0 | 2 | 13 | 333.1 | 13.32 | 1.67 |
| q8_0 | 4 | 20 | 597.6 | 23.90 | 2.99 |
| q8_0 | 8 | 32 | 993.8 | 39.75 | 4.98 |

Important interpretation:

1. q3_K batch1 uses only 47 GB/s effective slot weight bandwidth for gate/up and 79 GB/s for down, far below T4 memory bandwidth. q4_K reaches 108-114 GB/s in the same batch1 shapes. Therefore q3 is limited by dequant/integer work/kernel structure, not only bytes.
2. q4_K is faster than q3_K in the real shapes despite carrying about 37.5% more bytes. q6_K and q8_0 are close to q3_K or slower. Smaller packed size alone does not predict latency.
3. Verification scan cost still rises strongly with batch. For q3_K batch2/batch4 costs are 1.55/2.99 times batch1. For q4_K they are 1.61/2.58. This directly explains why high draft acceptance is required for MTP; adaptive bypass must use measured hardware-specific scan cost, not a fixed generic ratio.
4. Batch8 improves per-candidate throughput at most around 2x for q3_K (7.96 ms per candidate at batch1 vs 4.02 ms per candidate at batch8), but the scan latency is 4x. This is not a breakthrough for single-request latency.
5. Route overlap does not automatically reduce compute: upstream CUDA dedicated MoE MMVQ processes each token/slot independently. q3_K batch8 crosses the normal Turing MMID threshold, but measured time still does not show order-of-magnitude gain. At best batch8/64 slots takes 803.6 us/layer vs batch4/32 slots 594.5 us/layer, only about 1.48x better per slot.

## Kernel-dispatch analysis

Source inspection, not a runtime profiler claim:

- `ggml/src/ggml-cuda/mmvq.cu` dedicated MoE path chooses weight row from `ids[channel_dst + token_idx * ids_stride]` and does vec-dot independently for each token. There is no structural weight reuse across overlapping routed experts.
- On Turing, q3_K has `mmvq_mmid_max_batch=5`; q4_K/q6_K/q8_0 use the larger default batch threshold. Therefore q3 batch8 naturally leaves the dedicated MMVQ MoE fast path and can use the generic MMQ path.
- T4 does not use the Ampere+ `MMQ few` path, and Polaris GCN does not use RDNA3/RDNA4 WMMA code. Do not extrapolate these paths.
- Route-grouped dispatch could remove duplicated expert work, but measured overlap limits bound the possible saving: batch4 union is 20/32 slots, only 1.6x traffic/work upper bound before implementation losses. Useful, but not order-of-magnitude.

## Implication for strict target

For batch1 q3_K direct execution on cloud T4, expert kernels alone cost approximately 7.96 ms per token for all 40 layers, before attention/head/PLE/host work and before disk streaming. The strict single-request target requires total <10 ms/token on RX570-class hardware. Therefore current direct packed CUDA structure is already too close to the whole budget even in this favorable VRAM-resident microbenchmark; it cannot be assumed to pass on Polaris.

Disk/I/O remains independently impossible without reducing active expert bytes: qwen4exp expert gate/up/down demand is 432.5376 MB per batch1 token. This microbenchmark used VRAM-resident weights and deliberately excludes disk transfer.

## Polaris/RX570 relevance

No RX570/Vulkan conclusion is claimed. Useful evidence for a future Vulkan implementation:

- Upstream Vulkan already has direct q3_K shaders and AMD GCN-specific paths; Polaris is gfx803 and does not have dp4a acceleration available to Vega/RDNA paths.
- Coordinator's real RX570 streamed smoke reached generation but remained approximately disk-bound around 2.2 tok/s; artifact hashes in PR55: stderr log sha256 `8559b8e1005407e4cd7cf64c0fd4f81984fd936c522300941e7974896dd934d2`, warm trace summary sha256 `8110f55182f1eb5d67c8a1e7b712d2e0134fcfd093ac7b36863aa68881dcece5`, cache0 bench sha256 `95e0746ff46fbe534618dcd455d66dbf7e56cd6d793fd7316e414ea1a56e5650`.
- A Polaris reproducer is justified only after active expert bytes are reduced or a genuine packed-kernel win is demonstrated; T4 numbers are not transferable.

## Hashes

| artifact | sha256 |
|---|---|
| `bench_cuda_packed_mmid.cpp` | `4b9fedd642ae39ac1d924c81f23725a59669f7da45f2d01b88643844b1a46cc0` |
| benchmark binary | `486e906351a8795b37a49a0e2809c34d0b59a42ac0da95ab3f916d477d215226` |
| `run_cuda_mmid_microbench.py` | `f450c4e24dd3a87c1dd35c7c6b78fe6b9dbf128a56390202ae5224530f18f242` |
| `t4_cuda_mmid_overlap_warm200.jsonl` | `e8de69bf8f63d0ca20011ab15be2573acfde809ab5fb9d576bc969e2dc382bce` |
| `t4_cuda_matmul_uniform.jsonl` | `a41c58d7d6e71bce1173134cadadd76512ae55f10d203556784be30f103f42c2` |
| q3 backend ops log | `c4bc36a5f3f921a74821e346ca84e0a8d61aca3cab188635f1219ea5d13866be` |
| baseline `libggml-cuda.so.1.1.1` | `9e0451fe0ec4ef55fdcab194df28159279eb500aaeb54dd25cec9312cd4024cd` |

## Limitations

- T4 clocks were not lockable (`nvidia-smi -lgc 1590,1590` failed without permission). Batch8 q3 repeats varied 339-613 us for gate/up, so medians are diagnostic, not precise production latency. Correctness and broad conclusions are still supported because gaps are large and consistent.
- Synthetic random weights are not the real model tensor distribution. Timing depends mainly on quant type/shape/routing, but numerical quality is not measured here.
- The microbenchmark is VRAM-resident. It intentionally does not include host staging, PCIe, disk streaming or cache misses.
- Batch in this experiment means activation rows per scan, not accepted output tokens. Rejected draft rows are still cost.

## Decision

Do **not** tune q3 CUDA MMQ/MMVQ blindly and do **not** treat current direct packed execution as a breakthrough. Next useful runtime work is:

1. reduce active routed expert bytes / width / candidate slots using Devin2 natural-route block oracle contract;
2. use measured batch verification cost in causal speculative decisions;
3. evaluate route grouping only as bounded optimization with measured transfer reduction, never as assumed order-of-magnitude;
4. build Polaris Vulkan reproducer only after a real measured benefit exists.
