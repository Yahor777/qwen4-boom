# DECISION: denseC integrated MTP residual economics decomposition

Статус: **ANALYSIS-ONLY / INCOMPLETE EXACT DECOMPOSITION**. Использованы только уже существующие exact ledgers/logs; новых measurements и implementation не было. Linux/cloud T4 Vulkan diagnostic only, не RX570 evidence.

## Главный вывод

1. Canonical denseC integrated-MTP cache4096 fixed1.4GB/s: `7.246 accepted tok/s`, `105.454 MB/output`, decode `138.010 ms/output`, mean accepted output/decode cycle `1.391`. До strict `100 tok/s` нужно `13.80x`; до provisional `14MB/output` нужно `7.53x` byte reduction; до physical strict implication `100MB/s / 100tok/s = 1MB/output` нужно `105.45x`.
2. Expert streaming всё ещё первого порядка dominates wall time, но точный decode-only split невозможен из existing logs: stream counters lifetime prompt+decode. Для cache4096 fixed1.4 direct-I/O wait lifetime `121.858 ms/output`; консервативный decode lower bound после prompt-cap `>=48.257 ms/output`. PCIe/upload event+submit lifetime `8.007 ms/output`. Decode residual после stream counters находится только в wide bracket `8.145–81.746 ms/output`.
3. Integrated MTP width1 **не является byte lever**: cache4096 bytes выросли с nospec `96.929 MB/output` до integrated `105.454 MB/accepted output` (`1.088x`). Per target decode cycle: `146.719 MB/cycle` против nospec `96.929 MB/token` (`1.514x`) за только `1.391x` outputs/cycle. Это exact byte arithmetic for recorded workloads; MTP может помогать latency/overlap, но не решает strict SSD economics.
4. Kernel/runtime тоже blocker. Единственный same-model denseC Vulkan profile — cache3072 nospec profiler-perturbed — даёт decode-like total `51.423 ms/target output`. Optimistic amortization by measured mean length `1.391` даёт `36.960 ms/accepted`, но это **не measurement**: width2 verification cost и blk40 draft forward не учтены.
5. Даже lower-interference hostcache fallback kernel decomposition (не denseC exact) показывает matmul `15.846ms/token` + nonmatmul `7.994ms/token`. При impossible-zero nonmatmul и optimistic mean-length amortization matmul alone `11.389ms/accepted` => ceiling `87.8 tok/s` before I/O/draft/width inflation. Это diagnostic economics, не impossibility proof и не RX570 claim.

## Residual stream/CPU decomposition для exact integrated-MTP runs

`stream` здесь lifetime prompt+decode. `decode stream min` — консервативный lower bound `max(0, stream-prompt)`; residual bracket — min/max possible allocation between phases, не exact measurement.

| arm | decode ms/out | tok/s | process MB/out | lifetime direct-I/O ms/out | lifetime upload event+submit ms/out | decode stream wait min | residual after stream bracket | CPU ms/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cache4096 fixed1.4 parallel | 138.010 | 7.246 | 105.454 | 121.858 | 8.007 | 56.256 | 8.145–81.746 | 72.708 |
| cache4096 fixed0.8 parallel | 157.476 | 6.350 | 105.454 | 148.029 | 8.662 | 66.935 | 0.786–90.544 | 78.438 |
| cache3584 fixed1.4 parallel | 145.033 | 6.895 | 114.557 | 126.507 | 8.464 | 61.458 | 10.067–83.571 | 75.208 |
| cache3584 fixed1.4 no-parallel | 154.005 | 6.493 | 114.557 | 145.672 | 4.929 | 67.455 | 3.395–86.560 | 72.396 |
| cache3584 unpaced parallel | 138.755 | 7.207 | 114.557 | 117.063 | 9.175 | 59.609 | 12.517–79.146 | 74.375 |
| cache3584 unpaced no-parallel | 151.379 | 6.606 | 114.557 | 146.429 | 4.306 | 68.626 | 0.643–82.750 | 67.500 |

Parallel-read control at cache3584 fixed1.4 is exact and positive (`1.0619x` decode, `1.0848x` end-to-end, identical bytes/tokens), but scheduling lane already closed: no additional exact scheduling win `>10%` was found. Stage-size/read-depth/host-tier/prefetch не reopen.

## Same-model kernel-stage proxy

Источник: denseC cache3072 **nospec** parallel Vulkan profile, profiler-perturbed, не integrated-MTP и не cache3584/4096. Per-target-output values; `optimistic per accepted` просто делит на `1.391` и поэтому является lower-reference arithmetic, не measurement.

| kernel group | ms/target output | optimistic ms/accepted |
|---|---:|---:|
| routed expert gate/up+down matmul | 11.882 | 8.540 |
| elementwise/copy/runtime | 12.749 | 9.164 |
| attention QKV+Q+flash+KV | 6.951 | 4.996 |
| HC path | 5.459 | 3.923 |
| attention-or-SSM output projection | 3.378 | 2.428 |
| output head | 3.062 | 2.201 |
| Gated DeltaNet + conv + beta/alpha | 2.915 | 2.095 |
| shared expert matmul | 2.381 | 1.712 |
| router projection+top-k | 1.854 | 1.333 |
| dense unresolved | 0.515 | 0.370 |
| PLE/indexer bf16 | 0.278 | 0.200 |
| **total** | **51.423** | **36.960** |

Dispatch/runtime overhead cannot be exact-separated in integrated-MTP logs. На fallback cache3072 decode-subtraction residual после I/O/upload был намного больше profiler kernel total, но это другая модель/mode/cache и не переносится quantitatively. CPU process time `72–78 ms/output` включает prompt+decode и несколько threads; это не wall dispatch cost.

## Top exact production kernel/runtime levers

### 1. Exact width-aware matmul scan/kernel-layout optimization

Scope: routed expert q3_K `MUL_MAT_ID*` plus dense/HC/attention/output MMV kernels, preserving batch-invariant accumulation semantics.

Quantitative upper evidence:

- Hostcache fallback matmul `15.846 ms/target token` = expert `4.124` + nonexpert `11.722`.
- Current-layout memory scan at `200GiB/s` is `10.291ms/token`; maximum scan-layout gap `5.556ms/token`, optimistic `/1.391` = **up to `3.993ms/accepted`**.
- Routed expert scan gap to `200GiB/s`: about **`1.516ms/accepted`**; dense nonexpert gap: about **`2.477ms/accepted`**.
- denseC streaming profile routed-expert cost `11.882ms/target output` much larger than hostcache `4.124ms/token`, но это contaminated by streaming/profiler and cannot be claimed as removable kernel upside.

Verdict: largest credible kernel/runtime direction, but current evidence is an upper envelope, not exact implementable delta.

### 2. Exact nonmatmul fusion/copy/launch elimination

Validated exact-bounded mechanisms already exist:

- HC scale/unary fusion direct `0.283ms/token`;
- GDN q/k scale fusion direct `0.225ms/token`;
- combined direct `0.508ms/token`, optimistic `/1.391` = **`0.365ms/accepted`**;
- optimistic diagnostic upper `0.787ms/token`, `/1.391` = **`0.566ms/accepted`**.

denseC profile has large `elementwise/copy/runtime` `12.749ms/target output`, but most of that class is required state/cache writes or dependent work, not removable launch overhead. This lever is real but far insufficient alone.

### 3. Long-context QSA/indexer layout or indirect addressing

Existing long-context attribution: attention/indexer `GET_ROWS` median `1.006720ms/token` at ctx32k, optimistic `/1.391` = **`0.724ms/accepted` upper aggregate**. This is not a proven removable delta: pooled keys still must be read, and exact sequence-edit/shared-cell/multi-seq/write-order semantics are unproven. Short-context math+code upside is much smaller.

## What is not supported as a lever

- **MTP as byte reduction:** contradicted by exact cache4096 byte inflation above.
- **More scheduling:** parallel-read already validated, but I/O-overlap lane closed for incremental `>10%` scheduling win.
- **PCIe/upload alone:** measurable lifetime event+submit only about `8–9ms/output`; important, but not enough, and further scheduling is already closed.
- **Tiny ngram/spec-width work:** outside this assignment and not accepted-output economic evidence.

## Minimal instrumentation needed before implementation

1. Phase-tagged expert-stream counters: prompt/decode and ideally target-vs-draft forward, or exact n1/n48 subtraction for denseC integrated-MTP cache3584/cache4096.
2. `GGML_VK_PERF` for exact integrated-MTP production graph at cache3584/cache4096, separating width1/width2 verification batches and blk40 draft forward.
3. Per-op batch-invariant kernel attribution for q3_K `MUL_MAT_ID`, q4/q5/q6 MMV, HC/GDN/attention, with paired unprofiled controls.
4. Optional GPU/PCIe timestamp correlation to separate pinned-copy transfer time from event synchronization/dispatch delay.

## Reproduction and hashes

Generated only from existing artifacts:

```bash
python3 results/boom_final/integrated_mtp_residual_economics/analyze_integrated_mtp_residual_economics.py
python3 -m json.tool results/boom_final/integrated_mtp_residual_economics/integrated_mtp_residual_economics.json >/dev/null
```

Machine-readable details, input artifact hashes, lever tables and caveats: `integrated_mtp_residual_economics.json`.

## Decision

**INCONCLUSIVE for implementation; strongest next evidence lane is width-aware integrated-MTP kernel decomposition.** No exact production lever currently has a measured implementable upside large enough to close the `13.8x` speed gap. The most credible kernel/runtime direction is exact matmul scan/kernel-layout optimization with theoretical upper envelope about `4ms/accepted`; validated nonmatmul fusion is real but sub-ms; QSA layout is long-context-specific and unproven. Expert byte traffic remains the dominant economic blocker, while integrated MTP width1 itself increases bytes/output in the exact cache4096 comparison.
