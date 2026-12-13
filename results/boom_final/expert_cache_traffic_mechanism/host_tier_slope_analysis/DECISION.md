# DECISION: marginal cache-capacity slope and +512MiB host tier

Статус: **PASS для analysis-only extraction; FAIL CLOSED для немедленной production host-tier implementation при strict <=2GiB RAM**. Это только повторный разбор существующих artifacts; новые cache/policy sweeps не запускались. Это не RX570 результат и не host-tier performance measurement.

## Источники и воспроизведение

Скрипт: `extract_host_tier_slope.py` sha256 `043fa92b39519b8e247abeb8ba70eeab226b3496b40107b85d1b9151d2f5e60d`.

Output: `host_tier_slope_analysis.json` sha256 `52b087200e90370b66c4a7f68a51bb3d6dba0cf33b7f7d7bc27585e53ceef9d3`.

Воспроизведение:

```sh
python3 results/boom_final/expert_cache_traffic_mechanism/host_tier_slope_analysis/extract_host_tier_slope.py
```

Входные artifacts:

- `cache_policy_comparison.json` sha256 `552a09ed658675c0f1a48d94f851c90083d539455d2c83a365ee6133576f4797`
- `expert_cache_traffic_mechanism_summary.json` sha256 `2da5be5d3f0c2fb0aeb714f3c041119cadb9f6162ff9456a4e36d03e4ed8d754`
- `predictive_cache_policy_replay.json` sha256 `e22ead263e7c6791b7f7448a86c320d71a79a8ef829feab1b916b9775b087d40`
- `cache3072_memory_attribution.json` sha256 `cad04a3b38b3860450c349c38987247482ef7dda189bf340209cb657677082de`
- `decode_subtraction_summary.json` sha256 `2d686d399dce77fb433fe7c80c6c76f828fdd9bd7bca403af5920191ce933357`
- oracle calibration sha256 `6610fb270155f6a6c59fd97bce854a290e6bcb1c98742e8ca9974a6dcfc78981`, heldout `90298b0bffaa73ec3280fba8046ca5638b74fa7f9d2108cd65f1f06a0d67be5a`, combined `3cb76ee6a237fb1d46265e2433caf594fb0381832c44e339acd6812b853c83d3`

Допущения: expert payload slot `1,351,680 B`; math/code nospec trace decode uses `19,840`, что соответствует `62` decode tokens при `40*8` selections/token. Bytes ниже в binary MiB, если явно не указано decimal MB.

## 1. Exact same-distribution runtime-policy slope

Runtime-policy replay current CRF/LRU на math/code nospec trace:

| segment | добавлено | hit-rate gain | decode bytes saved | per slot | per GiB |
|---|---:|---:|---:|---:|---:|
| 396 -> 793 slots | 397 slots / 511.76 MiB | +16.704 pp | 68.902 MiB/output | 177.72 KiB/output | 137.87 MiB/output |
| 793 -> 1190 | 397 / 511.76 | +7.727 pp | 31.873 MiB/output | 82.21 KiB/output | 63.78 MiB/output |
| 1190 -> 1587 | 397 / 511.76 | +5.645 pp | 23.286 MiB/output | 60.06 KiB/output | 46.59 MiB/output |
| 1587 -> 2382 | 795 / 1024.80 | +6.179 pp | 25.490 MiB/output | 32.83 KiB/output | 25.47 MiB/output |
| 2382 -> 3176 | 794 / 1023.52 | +3.972 pp | 16.384 MiB/output | 21.13 KiB/output | 16.39 MiB/output |

Absolute decode-only rows: hit rate `0.4645/0.6315/0.7088/0.7652/0.8270/0.8667` at slots `396/793/1190/1587/2382/3176`.

Measured production-shaped sweep подтверждает тот же nonlinear sign на request-level process bytes:

| measured segment | process bytes saved | decode speed ratio |
|---|---:|---:|
| cache1024 -> 2048 (+794 slots) | 68.970 MiB/output | 1.4236x |
| cache2048 -> 3072 (+795 slots) | 35.080 MiB/output | 1.2796x |

Второй GiB дает только `50.9%` byte saving первого GiB. Это measured evidence of diminishing returns, хотя request-level bytes включают startup/prompt и не совпадают точно с decode-only simulation.

## 2. Same-distribution vs cross-domain evidence

Exact runtime-policy cross-domain capacity curve в existing artifacts **отсутствует**: math/code replay не содержит RU/EN runtime-policy rows. Поэтому exact cross-domain marginal hit-rate для текущего online CRF/LRU policy не извлекается без новых measurements.

Доступные cross-domain данные — static frequency transfer, не runtime online cache policy:

| train -> test | hit@793 | hit@1587 | hit@2382 | slope 793->1587 |
|---|---:|---:|---:|---:|
| math -> code | 0.2255 | 0.3546 | 0.4303 | +12.913 pp |
| code -> math | 0.2188 | 0.3605 | 0.4440 | +14.173 pp |

Absolute hit-rate низкий versus same-distribution static upper reference `0.5820` at 793 и runtime online hit `0.6315` at 793. Следовательно, prepackaged/static frequency profile не доказывает cross-domain byte savings, даже если capacity slope сохраняется.

Oracle Belady byte slope качественно одинаков на calibration и heldout, но exact magnitude меньше на heldout:

| split | 256->512MiB | 512->1024MiB | 1024->1536MiB |
|---|---:|---:|---:|
| calibration | 231.99 MB/token/GiB | 95.13 | 45.68 |
| heldout | 224.16 MB/token/GiB | 85.23 | 34.79 |
| combined | 228.07 MB/token/GiB | 90.18 | 40.24 |

Это не implementable-policy proof, а oracle upper-bound sensitivity. Вывод: diminishing slope устойчив across calibration/heldout, но exact runtime cross-domain extrapolation недоступен.

## 3. Linearity / extrapolation

Slope **не является linear enough для unrestricted extrapolation**.

Evidence:

- runtime-policy hit gain per GiB падает `33.42 -> 15.46 -> 11.30` pp/GiB на первых трех +512MiB intervals, затем `6.17 -> 3.97` pp/GiB на +1GiB intervals;
- decode byte saving per GiB падает `137.87 -> 63.78 -> 46.59` MiB/output/GiB, затем `25.47 -> 16.39`;
- measured sweep byte saving второго cache GiB только `50.9%` первого;
- oracle slope ratio следующего interval к предыдущему примерно `0.38-0.41`, затем `0.41-0.48`.

Допустим только локальный interpolation внутри уже измеренного short interval и с conservative concavity caveat. Linear extrapolation на большие cache sizes или другой domain будет завышать benefit.

## 4. +512MiB host tier value

Coordinator estimate: `+512MiB ~= 379 slots` at current implementation footprint. Existing artifact rows используют payload-only slot `1,351,680 B`, поэтому exact row — `397` payload slots per `511.76MiB`. Exact row at `+379` implementation slots отсутствует; поэтому два числа ниже различаются как optimistic exact payload-row и rough scaled sensitivity.

При cache1024 baseline (`793` slots) adding about +512MiB to `1190` payload slots:

- exact `397`-slot row: hit rate `0.6315 -> 0.7088` (`+7.727 pp`), decode misses `7311 -> 5778`, logical decode miss bytes `152.005 -> 120.132 MiB/output`;
- SSD/expert-miss byte reduction upper bound: `31.873 MiB/output`, `-20.968%`;
- rough scaling to `379` implementation slots: `30.428 MiB/output`, `-20.018%`, **not exact** because row1172 absent.

Critical-path arithmetic upper bound, assuming avoided SSD bytes proportionally reduce exposed direct-I/O wait and ignoring host-to-device PCIe transfer/copy cost:

| cache1024 arm | optimistic exact-row upper | rough 379-slot upper |
|---|---:|---:|
| default decode | `3.186 -> 3.742 tok/s` (`1.175x`) | `3.713 tok/s` (`1.166x`) |
| parallel-read decode | `3.972 -> 4.534 tok/s` (`1.141x`) | `4.505 tok/s` (`1.134x`) |

Это не measured speed. Host-cache hit still requires PCIe transfer to GPU or CPU-side compute; therefore actual speed benefit is strictly unproven and generally lower than this upper bound. The result only says the SSD-byte value is material at low cache capacity.

При cache2048+ marginal value существенно ниже: exact next +1GiB runtime segment saves `25.490 MiB/output` total (`25.47 MiB/output/GiB`), а следующий только `16.384`. Host tier наиболее осмыслен при small device cache/cache1024, not as an addition to already-large cache3072.

## 5. Strict <=2GiB RAM judgment

Resident-memory-only diagnostic accounting:

| baseline shape | VmHWM | headroom before tier | after +512MiB |
|---|---:|---:|---:|
| strict owner-like t2/b2/ub2 critical-path shape | 858.21 MiB | 1189.79 MiB | 677.79 MiB |
| older cache3072 post-request sweep shape | 1418.50 MiB | 629.50 MiB | 117.50 MiB |

Таким образом, +512MiB может fit resident-only в short bounded shapes, но older sweep оставляет только `117.5MiB` before long-context, ten concurrent requests, implementation metadata, pinned/staging buffers, fragmentation and driver/runtime variation.

Более важно: strict owner contract says RAM includes mmap/cache. Existing verbose memory attribution already reports `cpu_mapped_model_buffer = 2746.64 MiB` plus `vulkan_host_model_buffer = 272.81 MiB`. If mmap/cache is fully attributable as the contract states, current host mapping alone exceeds `2GiB` before any host tier. Поэтому host tier cannot be considered production-feasible under strict RAM unless memory attribution/layout is fundamentally redesigned or the contract interpretation is narrowed. Это не solved by making the cache small.

## Decision

**Byte economics: positive but diminishing.** A +512MiB capacity increment is materially valuable at cache1024 scale: exact same-distribution runtime replay gives `-20.97%` decode miss bytes for the +397 payload-slot row, with rough `-20.0%` if only 379 implementation slots. Value is much smaller at larger caches.

**Implementation under strict <=2GiB RAM: FAIL CLOSED / not worth implementing now as production direction.** It is blocked or at least severely constrained by inclusive mmap/cache RAM attribution, and host-hit PCIe/copy cost is unmeasured. A bounded diagnostic implementation could be justified only after memory ownership/attribution is redesigned and only behind an explicit opt-in flag; it should not displace kernel/runtime or payload-byte reduction work.

**Linearity: no.** Do not linearly extrapolate hit-rate or bytes/output improvements beyond local measured intervals.
