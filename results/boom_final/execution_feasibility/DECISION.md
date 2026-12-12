# Execution feasibility synthesis: speculation, dense compute, expert bytes

Status: FAIL_FOR_CURRENT_ARCHITECTURE_AS_STRICT_SPEED_PATH / HARD_EXPERT_BYTE_BLOCKER

## Scope

This synthesis combines only already measured or explicitly oracle-bounded
artifacts:

- T4 CUDA dense/head/PLE matmul microbenchmarks from `gpu_dense_execution`.
- T4 CUDA q3_K `MUL_MAT_ID` expert microbenchmarks from `gpu_packed_q3k`,
  including new batch8/batch16 repeated measurements.
- Devin2 natural-route MCT traces, grouped into adjacent-token scan blocks in
  `natural_route_blocks`.
- Scan-aware whole-expert LRU/Belady cache simulation with uniform exact q3d6
  expert size 1,351,680 B.
- Coordinator integrated exact-MTP scan/acceptance counts.

This is cloud T4/systems evidence only. It is not RX570/Vulkan evidence, not a
full end-to-end model wall prediction, and not a quality claim.

## Compute-side scan cost, assuming weights already resident on GPU

Dense values include dense PLE matmul upper shapes but exclude attention score
recurrence, KV/state traffic, scheduler, host I/O, draft generation, and all
streaming. Therefore these scan times are optimistic lower bounds, not full
model wall times.

| scan rows B | T4 dense+PLE ms/scan | q3_K expert ms/scan | optimistic scan ms | perfect-output upper bound |
|---:|---:|---:|---:|---:|
| 1 | 14.14 | 7.96 | 22.10 | 45 tok/s |
| 2 | 16.85 | 12.36 | 29.21 | 68 tok/s |
| 4 | 24.42 | 23.78 | 48.20 | 83 tok/s |
| 8 | 34.53 | 32.15 | 66.68 | 120 tok/s |
| 16 | 28.37 | 30.87 | 59.24 | 270 tok/s |

The batch8 expert timing has substantial unclocked T4 variance: a repeated
interleaved measurement gave 25.74 rather than 32.15 ms, making the batch8
optimistic scan 60.27 ms and perfect upper bound 133 tok/s. Batch16 dense is
nonmonotonic relative to batch8 because the CUDA kernels utilize larger tiles
more efficiently and clocks are not locked; use it only as a cloud diagnostic.

Even under these optimistic assumptions, batch sizes 1/2/4 cannot reach 100
accepted tok/s on T4. Batch8 needs at least about 6.0-6.7 accepted output rows
per 8-row scan; batch16 needs at least about 5.9 accepted output rows per
16-row scan. Existing exact integrated nmax2 evidence is far below that:
math/code produced 64 output tokens in 26 target scans (2.46 outputs/scan),
and Russian produced 64 in 38 scans (1.68 outputs/scan). Those nmax2 numbers
are not predictions for batch8/16, but they show that current draft quality is
not near the required long-chain acceptance.

## Hard byte-side blocker

Adjacent natural tokens are context-correlated, so grouping them is an
optimistic proxy for speculative scan rows: real divergent draft rows cannot be
assumed to overlap more. Full-width unique routed demand per scan is:

| scan rows B | unique routed bytes/scan | ideal bytes/output if every row accepted |
|---:|---:|---:|
| 1 | 432.54 MB | 432.54 MB |
| 2 | 670.98 MB | 335.49 MB |
| 4 | 1044.77 MB | 261.19 MB |
| 8 | 1626.35 MB | 203.29 MB |
| 16 | 2418.23 MB | 151.14 MB |

Scan-aware cache simulation shows that reuse does not rescue whole-expert
streaming. With a generous 2 GiB expert-only cache and offline Belady future
knowledge, mean missed bytes per ideal accepted output are:

| scan rows B | 2 GiB Belady miss/output | strict-budget multiple |
|---:|---:|---:|
| 1 | 64.82 MB | 64.8x |
| 2 | 64.97 MB | 65.0x |
| 4 | 65.28 MB | 65.3x |
| 8 | 65.53 MB | 65.5x |
| 16 | 67.23 MB | 67.2x |

This already assumes impossible-perfect acceptance of every row and ignores the
fact that dense weights/KV/runtime also need the strict memory budget. At 1
GiB the same oracle misses about 95-98 MB/output. LRU is worse. Width-only
scaling cannot fix this: even applying the absolute width320 lower-bound factor
0.625 linearly to the 2 GiB batch16 oracle gives about 42 MB/output, still 42x
the strict routed-only 1 MB/token budget, before dense/PLE/KV traffic.

## Decision

The current whole-expert q3d6 architecture has no credible strict 100 tok/s
path through kernel tuning, ordinary cache policy, MTP batch-shape tuning, or
width-only adaptive experts. Compute measurements do not rule out a speculative
system with much better long-chain acceptance, but the compulsory expert-byte
traffic does rule out the current execution representation under the strict
memory/SSD gates.

The only potentially meaningful continuation is a representation that reduces
actually required expert bytes by orders of magnitude while preserving quality
(for example a verified channel-sparse or otherwise restructured expert format),
plus a scan-aware cache/layout proof. A repacked layout must be evaluated as a
new experimental representation, not silently substituted for the frozen
checkpoint. Until such evidence exists, there is no basis for a Polaris/Vulkan
speed reproducer or for further blind CUDA kernel tuning.

## Artifacts

- `summary.json`: machine-readable scan/cache synthesis.
- `../natural_route_blocks/natural_route_blocks.json`: unique routed-byte unions.
- `../natural_route_blocks/scan_cache_bounds.json`: scan-aware LRU/Belady bounds.
- `../gpu_dense_execution/t4_cuda_dense_shapes_batch16.jsonl`: raw batch16 dense measurements.
- `../gpu_packed_q3k/t4_cuda_mmid_q3_batch8_16_repeat.jsonl`: raw repeated batch8/16 expert measurements.

Exact input model sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.
