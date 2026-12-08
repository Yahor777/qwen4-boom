# Phase 2B: strict performance bounds

## Units and model

All internal calculations use bytes. SSD target is exactly 100,000,000 bytes/s. Cache capacities use binary GiB. Reported MB are decimal.

Idealized read model:

- first access to an expert object is a cold miss;
- a repeated access is free only if the complete object remains cached;
- no partial expert reads;
- no latency/IOPS/filesystem/page-alignment cost;
- no compute, dequantization, router, dense weight, KV or activation cost;
- no writeback cost;
- oracle-style bounds know the future trace.

Therefore all tokens/s values below are optimistic bandwidth-only upper bounds for this narrow subsystem, not predictions for the complete model.

## Exact-object fractional LP

Phase 2 count-based Belady approximation is replaced by fractional interval LP. Exact compressed object bytes are derived from GGUF tensor bytes. Within a layer all routed expert objects have equal bytes because quantization type/shape are uniform; variation arises mainly across layers/allocation. There is no hidden per-expert size variation inside a single GGUF tensor.

For first 32 teacher-forced WikiText calibration tokens:

| capacity | online LRU hit bytes | fractional LP upper bound | miss MB/token at LP | bandwidth-only max tokens/s |
|---|---:|---:|---:|---:|
| 0.5 GiB | 0.585 | 0.728 | 103.0 | 0.970 |
| 1.0 GiB | 0.714 | 0.787 | 80.75 | 1.238 |
| 2.0 GiB | 0.783 | 0.787 | 80.75 | 1.238 |
| 4.0 GiB | 0.787 | 0.787 | 80.75 | 1.238 |

The flattening after 1–2 GiB is caused by cold misses and the small bounded trace. It does not mean larger real contexts never benefit from more cache.

Small synthetic validation confirms implementation consistency. A separate counterexample has LP optimum 8 vs exhaustive integer offline optimum 6, proving that fractional LP can strictly overestimate integral caching. It must be treated as optimistic relaxation.

## Does speculation fix bandwidth?

`experiments/phase2b_speculation_traffic.py` measures unique expert objects in non-overlapping windows of consecutive teacher-forced routing rows. It is not a real speculative decoder: there is no draft model, acceptance distribution, rollback, latency or KV cost. Even the most favorable interpretation is therefore optimistic for traffic reuse but pessimistic/agnostic in other dimensions.

Mean cold unique expert bytes per position:

| window length | unique MB/position | optimistic accepted tokens/s if whole window accepted |
|---:|---:|---:|
| 1 | 378.40 | 0.264 |
| 2 | 290.22 | 0.345 |
| 4 | 223.42 | 0.448 |
| 8 | 172.58 | 0.579 |
| 16 | 129.76 | 0.771 |
| 32 | 92.92 | 1.076 |

If only 75% equivalent accepted tokens are useful while the whole window is verified, the 32-window bound drops to 0.807 accepted tokens/s; at 50%, 0.538.

Interpretation: batching/speculation creates substantial expert reuse across positions, but even a perfect 32-token accepted window leaves about 92.9 MB of unique cold expert bytes per accepted token in this bounded trace. Speculation alone does not change the NO-GO bandwidth conclusion. Predictive prefetch can hide latency only if bandwidth demand is already below capacity; here it is not.

## Memory budget interaction

Even if cache capacity is hypothetically 1–4 GiB, the target system does not have that much free memory for expert cache after dense weights, runtime workspaces, KV/state, GPU staging and allocator overhead. Therefore the LP numbers are doubly optimistic: they assume both perfect offline knowledge and more free capacity than is actually available.

## Necessary condition

At 100 accepted tokens/s and 100 MB/s SSD, average miss traffic must be below 1 MB/accepted token. Current compressed routed traffic is:

- 378.4 MB/token before reuse/cache;
- 80.75 MB/token even at the 1 GiB fractional LP bound on the small trace;
- 92.9 MB/accepted token even with perfect 32-token oracle batching without cross-window cache.

Required improvement over these optimistic numbers is still roughly two orders of magnitude. This is a necessary condition that current compression/cache/speculation evidence does not satisfy.
