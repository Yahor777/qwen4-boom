# DECISION: resident-bank q4.5 packed GEMV feasibility probe

## Статус

INCONCLUSIVE for production, bounded PASS for executable measurement infrastructure. Не включать в canonical launch. Это не trained-student quality evidence и не RX570 evidence.

## Гипотеза

Resident bank16 q4.5 может убрать expert SSD traffic и уменьшить logical expert scan до `40*4*3*589824 = 283,115,520 B/scan` при contract correction Devin2: active compute 4 slots x 3 GEMV/token. Проверяемый вопрос: может ли реальный packed kernel выполнять эти GEMV достаточно быстро после dequant, а не только по byte arithmetic.

## Packed layout proxy

Proxy, не final Devin2 layout: group32, 4-bit weights, fp16 scale на группу. Row layout разделяет 16B packed nibbles и 2B scales, поэтому средняя плотность `4 + 16/32 = 4.5 bit/weight`. GEMV shapes по contract: up/gate `nin=2048,nout=512`, down `nin=512,nout=2048`, matrix bytes `589,824`.

## Исходные хэши

- CUDA source `bench_q45_gemv.cu` sha256 `593a6bc01bcd3a9c070ecf37c0af16d9375fcb3bf05f1796dcddc25d2c950c3e`
- CPU source `bench_q45_gemv_cpu.cpp` sha256 `acc991c09f9f05116671cb29d77e354a0c6b4e6a11b5991a9b3fe5ef4ff7d81f`
- CUDA binary used sha256 `c37cc90c1f726303daefc65fd0272ceeeea1832d43be574019f4da644efa64a9`
- CUDA raw jsonl sha256 `102fe2750c98adc7668f9e1dec70ec170709ba5da3da1d0b8b6731b8cc872807`
- CUDA summary sha256 after accepted-token terminology correction `758b65bde9f5339e796484e766d0dcb7062bbf6eba6227cf39b4aedbc4180517`
- CPU raw jsonl sha256 `277cf6450140ef4840d462efc0b38f7a8d9cb69f7c6688e13d7fe425ac53f2c1`
- CPU summary sha256 `4d315e78e9720e187b7e4d7305c7a5bba32347eece54b40a4563a05b07a08913`

## Точный запуск

```sh
nvcc -O3 -arch=sm_75 -std=c++17 bench_q45_gemv.cu -o /tmp/bench_q45_gemv
/tmp/bench_q45_gemv q45 <nin> <nout> <batch> 128 30
/tmp/bench_q45_gemv f16 <nin> <nout> <batch> 128 30

g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 bench_q45_gemv_cpu.cpp -o /tmp/bench_q45_cpu
/tmp/bench_q45_cpu <nin> <nout> <batch> 64 5 <threads>
```

Matrix coverage CUDA: up/gate and down, batch1/2/4/8, two rounds, plus f16 baseline batch1/4. CPU: same shapes, batch1/4, threads1/2.

## Measured CUDA/T4 results, batch1 single-request relevant

| kernel | up/gate us/matrix | down us/matrix | effective packed GB/s up | expert-only scan upper bound |
|---|---:|---:|---:|---:|
| q4.5 fp32 activations | 41.215 | 34.234 | 14.9 | 53.57 tok/s |
| q4.5 fp16xfp16 dtype-sensitive | 9.885 | 12.477 | 59.7 | 193.82 tok/s |
| f16 row-major baseline | 8.115 | 8.229 | 258.4 | 255.54 tok/s |

Формула upper bound: `480 = 40 layers * 4 slots * (2 up/gate + 1 down)` matrix evaluations per scan; batch1 fp16xfp16 `40*4*(2*9.885+12.477)=5.159 ms/scan`. Это expert GEMV only: dense backbone, output head, router, state, sampling, CPU/GPU synchronization и quality effects исключены. Batch>1 измерен как cost per verification scan, не accepted-token throughput.

Correctness: fp32-activation CUDA kernel совпал с CPU dequant row0 control в пределах `maxabs 1.17e-6` для up/gate и `6.34e-7` для down. fp16xfp16 variant имел `maxabs ~0.00633` на synthetic random control; он является dtype-sensitive upper-bound probe, не exactness-preserving kernel.

## CPU/AVX2-negative control

Simple AVX2-autovectorized CPU proxy на Xeon cloud: batch1 threads1 expert-only upper bound только `1.45 tok/s`, threads2 `1.88 tok/s`. Это не proof of best possible CPU implementation и не ggml k-quant optimized kernel; вывод только что naive scalar/nibble unpacking на CPU катастрофически compute-bound. Не использовать как blanket impossibility claim.

## Resources during CUDA matrix

Cloud T4 non-target. `nvidia-smi` sampling during matrix: 103 samples, average utilization 59.8%, peak 100%, memory sample range 212-579 MiB, max power sample 70.24 W. VM: 32 vCPU Xeon Platinum 8259CL, ~135 GB RAM, cloud Linux. Зарезервировано >8 GiB RAM и >40 GiB disk.

## Интерпретация

1. Byte arithmetic alone недостаточна: fp32-activation q4.5 dequant kernel на T4 только ~54 tok/s expert-only, ниже 100 even before dense/output/state.
2. fp16xfp16 probe показывает technically reachable expert-only upper bound ~194 tok/s на T4, но ценой dtype sensitivity и без quality/backend integration proof.
3. f16 row-major memory baseline быстрее по wall time despite 3.55x more bytes, значит unpack/dequant dominate naive q4.5 execution; packed format требует substantially better kernel/vectorization.
4. Resident bank alone не решает total active-byte wall: exact active/placement ledger показывает current batch1 logical scan 2.108 GiB/token, of which dense resident 1.777 GiB vs routed experts 0.433 GiB. Даже идеальное устранение/сжатие expert scan не приводит к целевым 1.1-1.6 GiB/token без dense/output restructuring.

## Limitations

- T4 CUDA is not RX570/Polaris. No Windows/native target claim.
- q4.5 layout is a proxy; final Devin2 packed layout may differ.
- Devin2 quality verdict is pending; if student quality fails, this kernel path is dead regardless of speed.
- CUDA kernels are benchmarks over repeated matrices, not integrated llama.cpp runtime ops.
- fp16xfp16 is dtype-sensitive and not exactness-preserving.
- CPU probe is intentionally simple and must not be cited as optimized CPU lower bound.
- No accepted-token throughput claim for batch>1.

## Decision

KEEP AS FEASIBILITY EVIDENCE ONLY. Do not integrate or enable. Next useful kernel work only after Devin2 quality PASS and final packed layout: implement vectorized k-quant-compatible q4.5 layout and exact correctness tests against the trained resident bank, with dense/output active-scan reduction as a separate required workstream.

## Portable Vulkan/AVX2 follow-up, 2026-12-13 morning

Дополнительный bounded probe выполнен по owner request compare AVX2/Vulkan Polaris-compatible paths. Vulkan shader не использует cooperative matrix, integer dot product или vendor-specific расширения в fp32 path; fp16xfp16 variant требует `shaderFloat16`, поэтому его переносимость на Polaris отдельно unverified. Исправлена реальная correctness bug first multi-row reduction variant: rows внутри workgroup читали lane-zero shared slot; после исправления fp32 spot checks совпадают с scalar dequant control в пределах `<=1.92e-7` abs на rows 0/middle/last для batch endpoints.

| path, batch1 | up/gate us/matrix | down us/matrix | expert slot GEMV ms/token | expert-only upper bound |
|---|---:|---:|---:|---:|
| Vulkan fp32 T4 | 39.58 | 22.48 | 16.263 | 61.49 tok/s |
| Vulkan fp16xfp16 T4 | 12.39 | 8.02 | 5.248 | 190.57 tok/s |
| AVX2 fp32 Xeon, 2 threads | 207.72 | 223.56 | 102.241 | 9.78 tok/s |

Batch4 Vulkan fp16xfp16 стоит `38.02 us` up/gate и `23.74 us` down per matrix, то есть `15.99 ms` за shared verification scan; это не accepted-token throughput, потому что acceptance/verification не измерены. CPU/AVX2 proxy остаётся неproduction-quality microkernel и cloud Xeon timings noisy; использовать только как evidence что scalar SIMD dequant путь далёк от цели, не как universal lower bound.

Artifacts/hashes:

- Vulkan source `bench_q45_gemv_vulkan.cpp` sha256 `5b91773852d8879ce42f071bb682e9d06e794364d5b6786e68945e0741c3eef9`
- fp32 shader `q45_gemv.comp` sha256 `701ba7e5ad9d27082bb2f4757b6bcd9e851716ca83a77858f8a2fb3c422887c6`; SPIR-V sha256 `89af18127e9170ca49a71b8b70a970c8a14563b56d648feec8a5f93e2470b21a`
- fp16xfp16 shader `q45_gemv_h2.comp` sha256 `802d990c698a8f601092e495c67b24a78efa00290d3284e96c342c29acc86847`; SPIR-V sha256 `de8043db6bc61a4531282475a35f7c93a3bf2a1414d6aaaf837463dddd448f36`
- AVX2 source `bench_q45_gemv_avx2.cpp` sha256 `960002c0fd10883c4b9c0a65e0c594005827a9afe62d01b295e6989e32c1f987`
- matrix jsonl sha256 `45adc6adc6d155a20de7541a7978df6caae7157d5c8e25d36d709e0ff88d8c52`
- summary json sha256 `e9d1be0707ce7ced06d796418044430e21f6272c513bd40c458bfbec795624de`

Interpretation unchanged but sharper: exact-ish fp32 dequant path remains below 100 tok/s even expert-only on T4; fp16xfp16 reaches expert-only upper bound but has dtype-sensitive errors (`spot max abs <=0.00432` batch1 random controls) and no trained-quality proof. Therefore this is not production PASS. Even if bank quality passes, dense/output active scan (`1.777 GiB/token` dense resident in current fallback ledger) remains the dominant unresolved wall.
