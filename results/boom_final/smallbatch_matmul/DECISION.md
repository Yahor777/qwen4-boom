# DECISION: small-batch batch-invariant MM/MMID prototypes

## Статус

FAIL for speed, INCONCLUSIVE as kernel infrastructure. Ни один из двух прототипов не восстановил стоимость multi-token verification до уровня, который может дать measured MTP speedup. Оба флага должны оставаться OFF и не считаются кандидатами на включение.

## Гипотеза

1. `GGML_CPU_REPACK_GEMM_SMALL_BATCH=1`: для batch rows 2/3 использовать тот же fixed-order GEMM, что и batch4+, через zero-padded 4-row tail. Ожидание: уменьшить повторное чтение весов по rows.
2. `GGML_CPU_TILED_DYNAMIC_ROWS=1`: в tiled MM/MMID microkernel вычислять только реальные activation rows вместо padded16. Ожидание: сделать force-invariant tiled kernels достаточно быстрыми для batch1-3.

## Исходные хэши и патчи

- checkpoint: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`, sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`
- repack smallbatch GEMM patch sha256 `9adbeaa62e92b28b5b4690611449ede19364f696db2ca97bcd208d7e4082d87b`
- tiled dynamic rows patch sha256 `8adcda4a6f9b9328afc8a7bf70ce593f60d4d060060df634e2393332f1b6eb93`
- benchmark harness source sha256 `ce4da3d08b2f68c85c1ea772f1b38f4539711b498a177e5e5ad229c3462960fb`
- AVX2 llama-server binary после экспериментальных патчей sha256 `aec4580944fc649915bf956237084ad355012762bac0103798443432d4c0d3ab`
- dry-run: оба patch применяются к pinned upstream `59b716523f1ba73be12a9f0f51eb4c072b7fa523` без ошибок

## Точный запуск

Decode scan benchmark, 48 scans после 768-token prefill chunks of 64, pinned `taskset -c 0-11`, `NTH=12`, model из checkpoint выше:

```sh
MODEL=/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
NTH=12 BATCH=<1|2|3> taskset -c 0-11 ./bench_decode_batch_avx2
```

Baseline exact config:

```sh
GGML_CPU_REPACK_BATCH_INVARIANT=1 \
GGML_CPU_DISABLE_TILED_MM=1 \
GGML_CPU_DISABLE_TILED_MMID=1 \
GGML_CPU_DISABLE_LLAMAFILE=1 \
GGML_CPU_FA_FIXED_SPLIT=1
```

Force-tiled dynamic config used the same repack/llamafile/fixedsplit controls plus:

```sh
GGML_CPU_TILED_MM_FORCE=1 GGML_CPU_TILED_DYNAMIC_ROWS=1
```

## Measured results: 48-scan median milliseconds per verification scan

| configuration | batch1 | batch2 | batch3 |
|---|---:|---:|---:|
| default non-exact control | 68.372 | 107.391 | 146.494 |
| current exact fixedsplit/disable config | 67.486 | 111.483 | 149.557 |
| force tiled padded16 | 316.663 | 352.061 | 393.224 |
| force tiled dynamic rows | 202.471 | 257.429 | 304.943 |
| exact + smallbatch GEMM | not run | 120.218 | 151.755 |

Dynamic rows ускоряет force-tiled примерно в 1.29-1.56x, но это всё ещё в 1.7-3.0x медленнее current exact config и в 1.4-3.0x медленнее default. Smallbatch GEMM немного замедляет batch2 (`111.483 -> 120.218 ms`) и batch3 (`149.557 -> 151.755 ms`).

## Exactness control

- tiled dynamic rows, fixed boundary short replay: `0/248320` differing floats for split boundaries 1, 46, 47; first generated IDs match (`328/328`).
- smallbatch GEMM, fixed boundary short replay: `0/248320` for split boundaries 46 and 47; first generated IDs match (`328/328`).
- Это не long-context, MTP, sampling, Vulkan, RX570 или 128K proof.

## Интерпретация

Verification cost растёт `~68 -> ~111 -> ~150 ms` для batch1/2/3 даже в fastest exact config. Попытка reuse через padded GEMM не ускоряет decode, потому что K-quants на AVX2 в основном compute-bound после кэширования activation; tiled kernels платят большой unpack/staging cost. Поэтому bottleneck нельзя объяснить только отсутствием simple reuse. Наиболее вероятная остаточная цена - непересекающиеся routed expert weights и реальная additional arithmetic verification, а не padded row slots сама по себе.

## Byte/resource ledger

- checkpoint file bytes: `18795708096`
- benchmark resident memory: около `20-21 GiB` RSS during mmap model execution on this VM
- active bytes per scan not directly measured; no traffic reduction claim
- VM: 32 vCPU Intel Xeon Platinum 8259CL cloud diagnostic, not Ryzen 5 5600/RX570 target

## Limitations

- AVX2 cloud CPU diagnostic only; no Vulkan/RX570 measurement.
- Natural long-context and integrated MTP not rerun for these negative prototypes.
- Dynamic rows implemented only for AVX2; VNNI/scalar/AVX paths accept the argument but do not use it.
- Fixed measurement uses one synthetic repeated-token decode harness and fixed prefill; it isolates scan cost but is not workload-complete.
- Patch defaults remain OFF; no enablement recommendation.

## Decision

FAIL for speed. Publish negative result. Do not enable either flag by default. Next useful direction is not more tiled padding control: measure/model expert-overlap and acceptance economics, or build a substantially different weight-stationary multirow Q3_K/Q4_K kernel only if profiling shows unpack/decode cost rather than unavoidable expert traffic.
