# DECISION follow-up: cache3072 memory attribution, asymptotic hit rate, predictive policy replay

Статус: **PASS для measurement/diagnostic; FAIL CLOSED для простых implementable predictive cache policies**. Это не RX570 результат, не production integration, не long-context/concurrency proof, не hidden-channel quality proof и не cache3072×MTP matrix.

## 1. Exact memory attribution cache3072 under 6 GiB VRAM contract

Verbose T4/Vulkan startup probe с теми же streaming/exact controls и production q3d6 artifact дал process VRAM `4865 MiB`, совпадая с cache3072 sweep maximum. Component attribution from server log:

| component | MiB |
|---|---:|
| Vulkan0 model buffer | 1695.04 |
| MoE cache | 3071.84 |
| KV buffers | 23.13 |
| recurrent state buffer | 63.09 |
| compute buffer | 5.7083 |
| unattributed driver/misc residual | 6.1917 |
| **total measured** | **4865.00** |

Host/non-VRAM allocations in same log: Vulkan_Host model `272.81 MiB`, CPU_Mapped model `2746.64 MiB`, Vulkan_Host compute `0.3345 MiB`. Startup process RAM was VmHWM `766,320,640 B`; post-request cache3072 sweep VmHWM was `1,487,409,152 B`.

Under corrected **6 GiB = 6144 MiB** contract:

- measured headroom: `6144 - 4865 = 1279 MiB` (`20.8%` of budget);
- component-sum headroom: `1285.19 MiB`;
- non-cache device/runtime footprint: `4865 - 3071.84 = 1793.16 MiB`;
- current cache has exactly `2382 slots` (`23.3%` of `40*256` keys, log says `7.4 tokens worth`);
- ignoring target scaling, `1279 MiB` is approximately `993` additional expert slots at `1.351,680 B` payload per slot, so capacity itself is not immediately blocked by 6 GiB in this c1024/one-seq diagnostic.

Critical limitation: this is **not** final-gate headroom. KV measured `23.13 MiB` at only c1024/one sequence. Linear extrapolation is about `231.3 MiB` for ten c1024 sequences and about `2891 MiB` for one 128K-token sequence before any compression/offload/sparsity mechanism. RS may also scale with active sequences. Therefore cache3072 is inside 6 GiB for the measured bounded shape, but long-context/ten-request feasibility remains unproven.

RX570 note: model/cache/KV/RS/compute component sizes are runtime/layout quantities, but Polaris Vulkan driver allocator behavior is not measured. `1279 MiB` headroom is substantial in this diagnostic, not an RX570 proof.

## 2. Cache placement tuning

Current implementation allocates MoE cache tensors with the device backend buffer type. `--moe-cache-cpu-share` controls CPU computation of misses; it is **not** a host/device cache placement knob. No existing split-placement tuning was found.

Moving cache capacity to host memory would not reduce logical expert payload bytes. A host-cache hit still requires PCIe transfer to GPU or CPU-side compute. It is a memory/latency/bandwidth tradeoff, not a byte-reduction mechanism. A full `3072 MiB` host cache would also exceed the strict 2 GiB attributable RAM contract before other host/model allocations. Partial host cache may be worth future measurement only after implementation; it is not currently available and cannot be claimed.

## 3. Steady-state asymptotic hit rate vs cold start

Exact runtime-policy replay on math/code nospec trace:

| slots | case | all decode hit | first half | second half | first 8 passes | last 8 passes |
|---:|---|---:|---:|---:|---:|---:|
| 793 | math | 0.6368 | 0.6183 | 0.6541 | 0.5766 | 0.6293 |
| 793 | code | 0.6262 | 0.6227 | 0.6295 | 0.6230 | 0.6129 |
| 1587 | math | 0.7580 | 0.7648 | 0.7516 | 0.7211 | 0.7152 |
| 1587 | code | 0.7725 | 0.7694 | 0.7754 | 0.7895 | 0.7602 |
| 2382 | math | 0.8189 | 0.8344 | 0.8043 | 0.8059 | 0.7621 |
| 2382 | code | 0.8352 | 0.8319 | 0.8383 | 0.8516 | 0.8297 |

Interpretation: hit rate reaches a plateau early. Cold-start/transient effects are visible mainly at slots793/math, but at larger caches first passes are often helped by prompt prewarming and later passes can be lower. Steady-state misses are therefore mostly working-set/policy effects, not merely initial cache fill.

Frequency skew is strong but task-dependent:

- decode uses `19,840`; active unique keys `4,216`; mean uses per active key `4.706`;
- `1,423` keys activate only once; maximum activation count is `61`;
- same-distribution oracle static top-N coverage: top793 `58.20%`, top1587 `78.22%`, top2382 `88.68%`, top3176 `94.76%`;
- per-layer top-k mean coverage: top8 `35.32%`, top16 `52.13%`, top32 `71.55%`, top64 `89.68%`, top128 `99.74%`.

The same-distribution top-N values are oracle references, not implementable predictors.

Infinite-capacity compulsory-miss floor after warmup+prompt in this bounded trace: combined hit rate `0.8946069`, `2,091` misses, `2,826,362,880 B` total decode miss bytes, or `45.586 MB` per decode forward. Per case: math hit `0.8653` / `58.253 MB` per decode forward; code hit `0.9239` / `32.920 MB`. Thus even perfect capacity/persistence does not reduce expert traffic below about `45.6 MB` per decode forward for these traces; payload reduction is required for a larger byte win.

## 4. Implementable predictive policy replay

Simple previous-token/persistence evidence:

- mean adjacent overlap is only about `3.6/8`, consistent with weak naive prediction;
- explicit pin-previous-pass LRU replay does not materially improve over plain LRU: at slots793 hit rate `0.6156` vs `0.6142`; at slots1587+ no difference; at slots396 it is worse (`0.4027` vs `0.4428`). LRU already captures most one-token recency.

Cross-domain static frequency transfer is poor:

| train→test | slots793 hit | slots1587 hit | slots2382 hit |
|---|---:|---:|---:|
| math→code | 0.2255 | 0.3546 | 0.4303 |
| code→math | 0.2188 | 0.3605 | 0.4440 |

Thus a statically packaged frequency profile does not generalize across these two task domains despite high same-distribution oracle coverage.

Next-expert transition prediction replay:

- cross-domain math→code: persistence `3.625/8`, marginal `1.071/8`, conditional transition `1.196/8`, conditional+persistence(w0.25) `2.801/8`;
- cross-domain code→math: persistence `3.657/8`, marginal `1.027/8`, conditional `1.128/8`, conditional+persistence(w0.25) `2.688/8`;
- within-case train/validation/test split: conditional+persistence selected w0.5. Math test `3.793/8` vs persistence-only `3.825/8` (worse); code test `3.396/8` vs persistence-only `3.207/8` (+0.189/8, small).

Decision: **fail closed** for simple previous-token/static-frequency/transition cache prediction. The large Belady gap is not captured by implementable hints tested here. A materially better policy would need richer context-aware prediction or runtime-online adaptation evidence, not just frequency tables or one-token hints.

## 5. Artifact hashes and reproduction

Exact scripts and outputs are in this directory:

- `analyze_predictive_cache_policy.py` -> `predictive_cache_policy_replay.json`
- `analyze_asymptotic_hit_rates.py` -> `asymptotic_hit_rate_analysis.json`
- `cache3072_memory_attribution.json`
- `cache3072_verbose_memory.log`

Exact reproduction commands:

```sh
python3 analyze_predictive_cache_policy.py ../traces/nospec.mct --out predictive_cache_policy_replay.json
python3 analyze_asymptotic_hit_rates.py ../traces/nospec.mct --out asymptotic_hit_rate_analysis.json
```

Memory command shape is recorded inside `cache3072_memory_attribution.json`.

## Limitations

- T4/Vulkan diagnostic only; no RX570 inference.
- No cache3072×MTP duplication; coordinator measures that separately.
- No hidden-channel quality or byte-economics claim; that analysis is conditional on downstream quality PASS.
- Replay uses math/code nospec traces only, with short decode horizons.
- Prediction replay is not a runtime patch and does not measure prefetch overlap; it fails earlier at prediction/cache-policy evidence level.
- No long-context, ten-concurrent-request, or full device/driver attribution validation.

## Final decision

**PASS**: cache3072 memory attribution is exact for the bounded production-shaped nospec Vulkan runtime and leaves `1279 MiB` measured headroom under 6 GiB in c1024/one-seq shape.

**FAIL CLOSED**: simple implementable predictive cache policies using previous-token/static frequency/transition hints do not capture the large offline cache headroom robustly. Cache placement tuning is not currently available and would not reduce bytes anyway.
