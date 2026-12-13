# Output-head Vulkan mmvec kernel frontier

Статус: **ТОЛЬКО DIAGNOSTIC / без изменения модели или runtime**. Это cloud NVIDIA T4 kernel-frontier artifact с Polaris-like feature disables, а не RX570 performance claim. Качественная GGUF surgery здесь не выполняется и не обосновывается.

## Вопрос

Production output head: `MUL_MAT_VEC m=248320 n=1 k=2048`, production weights `q5_K`, activation `f32`. Нужно было проверить, дают ли более простые форматы (`q5_0`, `q4_0`, `q8_0`) выигрыш из-за instruction-heavy K-dequant, или доминируют scanned bytes.

## Метод

Test-only patch `test-backend-ops-output-head-cases.patch` sha256 `4cd7aa40fb6f5452173514064503a5784c3484b94cf10a44f1d6339310c3a8cd` добавляет exact synthetic perf cases:

```cpp
test_mul_mat(type_a, GGML_TYPE_F32, 248320, 1, 2048, {1, 1}, {1, 1})
```

Команда, три независимых процесса:

```sh
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 test-backend-ops perf -b Vulkan0 -o MUL_MAT -p 'm=248320'
```

Device stderr: Tesla T4, fp16=1, bf16=0, fp4=0, warp size 32, shared memory 49152, integer dot 0, matrix cores none. Это соответствует feature-control boundary, но не воспроизводит архитектуру Polaris.

Важная граница измерения: `test-backend-ops perf` делает warmup и повторяет back-to-back graph nodes минимум одну секунду. Это амортизирует command submission/sync и измеряет kernel throughput frontier, а не production single-op latency. Поэтому эти числа могут быть ниже VKPERF production fragment.

## Результаты

Scan bytes - exact quantized weight bytes одной output-head matrix. Effective scan = weight bytes / measured mean time. Workgroup triple = rows-per-workgroup / threads-per-workgroup / dispatch x workgroups на T4.

| type | mean ms/output | repeat range ms | scan bytes | effective scan GB/s | shader | T4 rows/threads/wg |
|---|---:|---:|---:|---:|---|---:|
| `q5_K` | 2.623 | 2.557-2.753 | 349,634,560 | 133.3 | `mul_mat_vec_q5_k_f32_f32` | 2 / 32 / 124,160 |
| `q4_K` | 2.083 | 1.937-2.190 | 286,064,640 | 137.3 | `mul_mat_vec_q4_k_f32_f32` | 2 / 32 / 124,160 |
| `q3_K` | 2.694 | 2.615-2.826 | 218,521,600 | 81.1 | `mul_mat_vec_q3_k_f32_f32` | 2 / 32 / 124,160 |
| `q8_0` | 3.525 | 3.371-3.812 | 540,344,320 | 153.3 | `mul_mat_vec_q8_0_f32_f32` | 1 / 32 / 248,320 |
| `q5_0` | 2.900 | 2.744-3.036 | 349,634,560 | 120.6 | `mul_mat_vec_q5_0_f32_f32` | 2 / 32 / 124,160 |
| `q4_0` | 2.127 | 2.092-2.168 | 286,064,640 | 134.5 | `mul_mat_vec_q4_0_f32_f32` | 2 / 32 / 124,160 |
| `f16` | 3.715 | 3.714-3.715 | 1,017,118,720 | 273.8 | `mul_mat_vec_f16_f32_f32` | 2 / 32 / 124,160 |
| `bf16` | 3.711 | 3.711-3.712 | 1,017,118,720 | 274.1 | `mul_mat_vec_bf16_f32_f32` | 2 / 32 / 124,160 |

Raw repeat values находятся в `output_head_kernel_frontier.json` и raw stdout files. Repeat variance: q4_K около 12%, q8_0 около 12.5%, q5_K около 7.4%; f16/bf16 почти constant. Крупные выводы стабильны во всех трёх repeats.

## Shader/reduction notes

Поскольку integer dot product disabled, quantized-activation `q8_1` path не используется. Все quantized rows используют direct `*_f32_f32` dequant-matvec shader с f32 activations.

Measured T4 selection использует subgroup reduction и small/subgroup workgroup class, потому что `m=248320` больше large-workgroup heuristic. K-quants используют subgroup16 pipeline family с forced subgroup size 32 на T4. Rows per workgroup на T4:

- q3_K/q4_K/q5_K: 2 rows, 32 threads, 124,160 x-workgroups
- q4_0/q5_0: 2 rows, 32 threads, 124,160 x-workgroups
- q8_0: 1 row, 32 threads, 248,320 x-workgroups
- f16/bf16: 2 rows, 32 threads, 124,160 x-workgroups

Static source-derived AMD_GCN tuning отличается: K-quants и q4_0/q5_0 используют 4 rows/workgroup, q8_0 - 2 rows/workgroup, wave64. Это не measured и не может экстраполироваться на RX570.

## Интерпретация

1. **q8_0 проигрывает абсолютно.** Mean 3.525 ms против production q5_K 2.623 ms, несмотря на simpler decode. Effective scan rate у него highest among quants (около 153 GB/s), но он сканирует 540,344,320 B вместо 349,634,560 B.
2. **q5_0 не подтверждает simple instruction-bound hypothesis.** При exactly equal bytes с q5_K q5_0 медленнее в каждом repeat; mean 2.900 ms против 2.623 ms.
3. **q4_0 и q4_K почти равны при equal bytes.** Mean q4_K 2.083 ms, q4_0 2.127 ms. q4_K имеет best mean absolute kernel time в этом frontier.
4. **q3_K не является free win.** Он сканирует меньше всех bytes, но достигает только около 81.1 GB/s effective; mean 2.694 ms, хуже q4_K и немного хуже q5_K.
5. **f16/bf16 memory-shaped и stable.** Около 3.71 ms и 274 GB/s effective scan, но scan/package cost prohibitive.

## Package arithmetic

Current complete package baseline: `19,761,910,616 B`.

- q8_0 output head: `540,344,320 B` против q5_K `349,634,560 B`, delta `+190,709,760 B`; package becomes `19,952,620,376 B`, headroom under 20e9 только `47,379,624 B`.
- q4_K или q4_0 output head: `-63,569,920 B`; package becomes `19,698,340,696 B`.
- q3_K output head: `-131,112,960 B`; package becomes `19,630,797,656 B`.
- q5_0 exactly package-neutral in bytes относительно q5_K.

## Decision

**Kernel-frontier result: q8_0 rejected по performance ещё до quality; q5_0 rejected как performance hypothesis при equal bytes; q4_K/q4_0 - единственный интересный lower-byte frontier, причём q4_K немного лучше в T4 diagnostic.** Это не рекомендация менять модель. Любая фактическая GGUF surgery требует отдельной exact quality validation в quality/model lane.

## Limitations

- Cloud T4 diagnostic only; нет RX570/WDDM claim.
- Polaris-like disables не эмулируют AMD GCN wave64, cache behavior, memory bandwidth, driver или architecture-specific row tuning.
- Repeated back-to-back kernel measurement амортизирует submission/sync и не представляет полную production single-token latency.
- Synthetic standard-test quantized weights; нет quality conclusion.
- BF16 row - fallback/emulated measurement с bf16 feature disabled, не target-native BF16 path.
