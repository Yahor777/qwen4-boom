# DECISION: async host-tier probe, cache3584 integrated MTP

Статус: **FAIL CLOSED for cache3584 integrated-MTP / exactness PASS / zero measured host-tier hits**. T4/Linux/Vulkan diagnostic only, не RX570 inference и не production/default enablement.

## Shape

Baseline vs async hosttier384 on denseC integrated blk40 MTP, cache3584, `draft-mtp nmax1/pmin0.5/nmin1`, strict `taskset -c 0,1`, `t2/b2/ub2`, pipeline ON, parallel-read ON, stats-nohash, fixed `LLAMA_BOOM_IO_MAX_BPS=1400000000`, math+code, 48 accepted outputs/case, one repeat. No host-tier canonical integration, no read-depth, no external draft, no speculative prefetch.

Model sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`. Runtime reference source sha256 `a26574701f8097c9bcc5e8d22995f115656851e6773da01335bd747de3dd9865`; `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; `libllama.so.1.1.0` sha256 `e84b5ed98ed7c6a835708d3c5a757c57771d3367926376d03a1afda0ac30539d`.

## Results, 96 accepted outputs per arm

| metric | baseline | async hosttier384 | host/base |
|---|---:|---:|---:|
| accepted decode tok/s | 6.673624 | 6.426045 | **0.962902x** |
| accepted end-to-end tok/s | 4.376086 | 4.235779 | **0.967938x** |
| process read MiB/output | 113.020827 | 113.020827 | **exactly 1.0x** |
| physical disk read MiB/output | 113.020827 | 113.020827 | **exactly 1.0x** |
| process CPU ms/output | 77.500000 | 122.708333 | **1.583333x** (+45.208333) |
| direct-I/O read wait ms/output | 131.493191 | 132.058193 | 1.004297x |
| max process VRAM | 5184 MiB | 5184 MiB | unchanged |
| final VmRSS/VmHWM | 1,334,079,488 B | 1,763,508,224 B | **+429,428,736 B** |
| final RssAnon | 414,306,304 B | 843,735,040 B | **+429,428,736 B** |
| final RssFile | 919,773,184 B | 919,773,184 B | exactly unchanged |

Exact math/code token/content hashes matched across arms. Draft mechanics also matched (`math 19/25`, `code 22/24` accepted/generated); rejected drafts were not counted as output.

Host-tier counters:

| counter | value |
|---|---:|
| entries/resident payload | 595 / 401,899,520 B of 402,653,184 B capacity |
| hits / misses | **0 / 16,042** |
| hit bytes | **0** |
| inserted bytes | 10,841,825,280 |
| evicted bytes | 10,439,925,760 |
| insertion copy time | **37.920303 ms/output** |
| residual main-thread insertion wait | **4.803574 ms/output** |

## Interpretation

At cache3584 integrated-MTP, the host tier was populated and evicted continuously but produced **zero hits** in this bounded shape. Consequently bytes were exactly unchanged while anonymous RAM increased by `429.4 MiB` and CPU increased by `45.21 ms/output`. The async mechanism still kept direct insertion wait small (`4.80 ms/output`), but without hits there is no benefit to offset copy/allocator/cache pollution, so decode fell to `0.9629x`.

This is mechanistically consistent: at the larger cache3584 working point, reuse that occurs within the device cache never reaches the host tier; only evicted experts are inserted, and this short trace did not reuse them after eviction. A host tier can only help in the narrow reuse-distance band beyond device-cache capacity but within host-tier capacity. That band was measurable at cache1024 but absent here.

Memory feasibility remains open rather than assumed: final VmRSS/VmHWM `1.7635 GB` is below 2GiB in this short text-only shape, leaving only about `284 MiB` before 2GiB, with no long-context KV/vision/concurrency margin. The increase is exactly anonymous memory (`RssAnon +429.4 MiB`); file-backed resident pages did not change.

## Decision

**FAIL CLOSED for cache3584 integrated-MTP.** Do not enable or recommend host-tier for the current vision-fitting cache3584 shape. The async prototype removes much of the synchronous critical-path copy but does not remove total CPU/RAM cost, and at cache3584 it bought zero bytes in this exact probe. No further host-tier iteration is justified without a measured reuse-distance band or a zero-copy/selective-insertion design.

## Limitations

- One repeat, two prompts, n48, cold start; zero-hit result is bounded to this shape and does not prove zero reuse for all workloads/cache states.
- Text-only lane; vision capability/memory not measured here.
- T4/Linux/Vulkan diagnostic only; no RX570 inference.
