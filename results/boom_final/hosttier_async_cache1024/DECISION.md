# DECISION: async host-tier prototype, cache1024 nospec

Статус: **implementation prototype PASS / parallel compatibility PASS / exactness PASS / speed INCONCLUSIVE-neutral / not a host-tier recommendation**. T4/Linux/Vulkan diagnostic only, не RX570 inference и не production/default enablement.

## Prototype

- Model: immutable owner fallback `/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`, sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`.
- Default-off diagnostic env: `LLAMA_BOOM_MOE_HOST_TIER_MIB=384`; no production default and no owner instruction change.
- Prototype mechanism: verbatim expert payload insertion into an LRU host tier is moved to a helper thread. Pinned stage memory is not reused until both the GPU upload event and the asynchronous insertion job for that stage are complete. Host entries use shared ownership so eviction cannot invalidate an in-flight hit copy. Parallel-read remains enabled; the old hard incompatibility was removed.
- Source reference: `llama-moe-cache.async-hosttier.cpp` in this artifact. Final reference source sha256 `a26574701f8097c9bcc5e8d22995f115656851e6773da01335bd747de3dd9865`; diff reference `async-hosttier-implementation.diff`.
- Cache1024 measurement used the same functional mechanism before one final stats-only host-upload accounting patch. Therefore raw `host_tier_uploaded_bytes` is zero even though hits occurred; hit bytes/counts and all speed/byte results are valid. Final rebuilt runtime used for the later MTP probe: `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`, `libllama.so.1.1.0` sha256 `e84b5ed98ed7c6a835708d3c5a757c57771d3367926376d03a1afda0ac30539d`.

## Shape

Baseline vs hosttier384, cache1024 nospec, production fallback, strict `taskset -c 0,1`, `t2/b2/ub2`, pipeline ON, parallel-read ON, stats-nohash, fixed `LLAMA_BOOM_IO_MAX_BPS=1400000000`, math+code, 48 accepted outputs/case, one repeat. No MTP/speculation, no read-depth, no host-tier canonical integration.

## Results, 96 accepted outputs per arm

| metric | baseline | async hosttier384 | host/base |
|---|---:|---:|---:|
| accepted decode tok/s | 3.443252 | 3.459982 | **1.004859x** |
| accepted end-to-end tok/s | 2.608209 | 2.606389 | **0.999302x** |
| process read MiB/output | 233.947168 | 227.798939 | **0.973720x** (-6.148229) |
| physical disk read MiB/output | 233.947168 | 227.798939 | **0.973720x** |
| process CPU ms/output | 95.104167 | 176.041667 | **1.851041x** (+80.9375) |
| direct-I/O read wait ms/output | 276.682213 | 264.956080 | **0.957619x** |
| max process VRAM | 2814 MiB | 2814 MiB | unchanged |
| final VmRSS/VmHWM | 1,028,620,288 B | 1,454,247,936 B | **+425,627,648 B** |
| final RssAnon | 392,450,048 B | 817,934,336 B | **+425,484,288 B** |
| final RssFile | 636,170,240 B | 636,313,600 B | +143,360 B |

Exact math/code token and content hashes matched across arms.

Host-tier mechanism counters:

| counter | value |
|---|---:|
| entries/resident payload | 595 / 401,899,520 B of 402,653,184 B capacity |
| hits / misses | 873 / 33,347 |
| hit rate by bytes | **2.5502%** |
| hit bytes/output | 6.143573 MB |
| inserted bytes | 22,537,461,760 |
| evicted bytes | 22,135,562,240 |
| insertion copy time | **74.201184 ms/output** |
| hit copy time | 1.254294 ms/output |
| residual main-thread insertion wait | **7.089701 ms/output** |

## Interpretation

The async prototype did move most insertion copy cost off the immediate read/upload path: residual insertion wait was only `7.09 ms/output` despite `74.20 ms/output` insertion copy work. Parallel-read is now mechanically compatible and exact. However, total CPU cost still nearly doubled (`1.851x`) because copying every miss into a small mostly-evicting tier is expensive. The resulting decode speed was only `+0.49%` and end-to-end `-0.07%` in one repeat, i.e. neutral within measurement noise, while byte reduction was only `2.63%` at tier384.

Resident memory attribution is exact: the increase is essentially all anonymous host-tier payload/allocator memory (`RssAnon +425.5 MiB`), not file-backed model pages (`RssFile ~unchanged`). In this short cache1024 nospec shape VmRSS/VmHWM `1.454 GB` is below 2GiB, but this is not a production memory pass.

## Decision

**Do not claim host-tier yet.** The prototype proves async insertion and parallel-read can be exact and mechanically compatible, but cache1024 speed is only neutral while CPU and anonymous RAM costs are large. It justifies at most bounded follow-up measurements, not canonical integration or owner instructions.

## Limitations

- One repeat, two prompts, n48, cold start; decode difference is within noise.
- tier384 hit rate is lower than prior tier512 (`2.55%` vs prior `6.91%`); capacity and asynchronous visibility are confounded, so this is not a clean capacity-only comparison.
- `host_tier_uploaded_bytes` instrumentation was missing in this cache1024 run due the stats-only ordering note above.
- T4/Linux/Vulkan diagnostic only; no RX570 inference.
