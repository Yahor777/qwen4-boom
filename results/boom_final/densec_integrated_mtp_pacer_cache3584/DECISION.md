# DECISION: denseC integrated blk40 MTP cache3584 pacer sensitivity

Статус: **MEASUREMENT PASS / exactness across rates PASS / 0.8GB/s cap materially binding / cache3584 increases byte cost vs cache4096**. T4/Linux/Vulkan diagnostic only, не RX570 inference и не production/release claim.

## Inputs and execution shape

- Model: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`, bytes `19,200,874,912`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`.
- Runtime is the same rebuilt diagnostic runtime as cache4096 pacer lane: `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; `libllama.so.1.1.0` sha256 `ec20f8329d90a4c5c026de4c1f2d9873b721ecd86c89a1bd2aac3f3c97c39dfb`; integrated resident-blk40 patch sha256 `8a122ee71770aafa1ffe732ba55fcc6980f59267fe8d1d64c5076a090fcd1c57`.
- Both arms: denseC integrated blk40 MTP, cache3584, `draft-mtp nmax1/nmin1/pmin0`, strict `taskset -c 0,1`, `t2/b2/ub2`, parallel-read on, stats-nohash on, `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1`, math+code, 48 accepted outputs/case, one repeat, no host-tier, no read-depth, no external draft, no unpaced control.
- Only intended difference: `LLAMA_BOOM_IO_MAX_BPS=800000000` vs `1400000000`. The control is a centralized paced model-read path, not an expert-only limiter; startup/non-expert reads are paced too.
- Coordinator context classifies cache3584 as the vision-fitting configuration (`5765 MiB` vision probe) and cache4096 as text-only (`6275 MiB` probe). This lane itself ran text math+code only and did not independently validate vision.

## Main comparison, 96 accepted outputs per arm

| metric | 0.8 GB/s pacer | 1.4 GB/s pacer | 1.4/0.8 |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 5.907085 | 6.891213 | **1.166601x** |
| accepted end-to-end tok/s | 3.835176 | 4.487681 | **1.170137x** |
| process read MiB/output | 114.556715 | 114.556715 | **exactly 1.0x** |
| physical disk read MiB/output | 114.556715 | 114.556715 | **exactly 1.0x** |
| disk write MiB/output | 0.028715* | 0.015729 | small noise |
| process CPU ms/output | 78.020833 | 74.791667 | **0.958611x** |
| max process VRAM | 5184 MiB | 5184 MiB | identical |
| headroom to 6GiB process VRAM | 960 MiB | 960 MiB | identical |
| final VmRSS/VmHWM | 1,339,895,808 B | 1,336,958,976 B | -2,936,832 B |
| aggregate paced wait ms/output** | 70.086677 | 34.415650 | **0.491044x** |
| logical streamed read bytes | 10,989,158,400 | 10,989,158,400 | exactly equal |

\* Exact write value is in the JSON summary; it is not part of the speed mechanism and is treated as noise.

\** Rate-ledger paced wait is aggregate over server lifetime including model-load/prompt activity, so it is not a pure steady-state decode-only attribution.

Per-case decode:

| case | 0.8 GB/s tok/s | 1.4 GB/s tok/s | exact tokens/content across rates? | read MiB/output |
|---|---:|---:|---|---:|
| math | 5.379852 | 6.276368 | yes | 133.522347 |
| code | 6.253850 | 7.295443 | yes | 95.591083 |

Draft mechanics were identical: `41` accepted draft tokens out of `52` generated (`78.846%` aggregate; math `19/27`, code `22/25`). Rejected drafts were never counted as output.

## Streamed-I/O timing counters

| metric | 0.8 GB/s | 1.4 GB/s | delta |
|---|---:|---:|---:|
| direct-I/O read wait main thread ms/output | 159.177144 | 128.257525 | **-30.919619** |
| parallel-read wait ms/output | 62.644759 | 38.903994 | **-23.740766** |
| pinned upload event sync ms/output | 7.550857 | 7.232669 | -0.318188 |

Because process/disk/logical bytes are exactly unchanged, these are pacing/timing effects rather than byte-count or expert-selection changes.

## Cross-cache context vs previous cache4096 lane

Same model/runtime/shape, but cache4096 was text-only under the coordinator vision classification. Direct cross-cache comparison:

| metric at same rate | cache3584 / cache4096 |
|---|---:|
| decode, 0.8GB/s | **0.930225x** (`5.907085` vs `6.350169`) |
| decode, 1.4GB/s | **0.951059x** (`6.891213` vs `7.245833`) |
| end-to-end, 0.8GB/s | **0.952849x** |
| end-to-end, 1.4GB/s | **0.955166x** |
| process read MiB/output | **1.086318x** (`114.556715` vs `105.454123`, +9.102592) |
| process VRAM | **-510 MiB** (`5184` vs `5694`) |
| headroom to 6GiB | `960` vs `450 MiB` |

Token hash prefixes were identical across cache sizes as well (`math bee0e3a4`, `code b034e2ef`), but full quality/generality is not proven by this short sample.

## Interpretation

Decode latency per accepted output was `169.288 ms` at 0.8GB/s and `145.112 ms` at 1.4GB/s. The theoretical serialized read time of the measured `114.557 MB/output` is:

\[
114.557/0.8 = 143.196\ \text{ms/output at 0.8GB/s}
\]

\[
114.557/1.4 = 81.826\ \text{ms/output at 1.4GB/s}
\]

Thus cache3584 is even more pacer-sensitive than cache4096: the same 1.75x rate increase produced `1.1666x` decode here versus `1.1410x` at cache4096. The smaller vision-fitting cache reduces process VRAM by `510 MiB` and creates much more 6GiB headroom, but costs `8.63%` more streamed bytes and about `4.9-7.0%` accepted decode speed in this matched diagnostic shape. This is a real capacity/bytes/speed tradeoff, not a free memory saving.

## Limitations

- One repeat per rate, two prompts, short n48 generation, cache cold-start included; ordering was 0.8 then 1.4GB/s.
- Text-only lane. The vision-fitting classification is coordinator context; this lane did not load mmproj or measure vision quality/latency/memory.
- Rate-ledger totals include startup/model-load activity; they are matched sensitivity counters, not pure decode-only pacing time.
- Process/disk read bytes are attributed ledger counters, not perfect physical-sector proof.
- nmax1 requires opt-in `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` at ub2; diagnostic, not canonical relaxation.
- T4/Linux/Vulkan only. No RX570/owner-hardware inference. No unpaced control was rerun.

## Decision

**Pacer sensitivity PASS and stronger at cache3584**: `0.8 -> 1.4GB/s` improves accepted decode `5.907 -> 6.891 tok/s` (`1.1666x`) at exactly unchanged `114.557 MiB/output` and identical token arrays. **Cache3584 is not free**: it buys `510 MiB` process-VRAM headroom versus cache4096 but costs `+8.63%` bytes/output and `4.9-7.0%` speed in this text diagnostic. If vision capability is mandatory, cache3584 is the viable memory point, but byte reduction/cache policy remains the critical speed lever.
