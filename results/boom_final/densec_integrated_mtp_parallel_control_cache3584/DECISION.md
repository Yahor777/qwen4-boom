# DECISION: denseC integrated blk40 MTP cache3584 parallel-read control

Статус: **MEASUREMENT PASS / exactness PASS / parallel-read remains beneficial at fixed 1.4GB/s**. T4/Linux/Vulkan diagnostic only, не RX570 inference и не production/release claim.

## Inputs and execution shape

- Model: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`, bytes `19,200,874,912`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`.
- Runtime: `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; `libllama.so.1.1.0` sha256 `ec20f8329d90a4c5c026de4c1f2d9873b721ecd86c89a1bd2aac3f3c97c39dfb`; integrated resident-blk40 patch sha256 `8a122ee71770aafa1ffe732ba55fcc6980f59267fe8d1d64c5076a090fcd1c57`.
- Both arms: denseC integrated blk40 MTP, cache3584, `draft-mtp nmax1/nmin1/pmin0`, strict `taskset -c 0,1`, `t2/b2/ub2`, pipeline ON, stats-nohash, fixed `LLAMA_BOOM_IO_MAX_BPS=1400000000`, math+code, 48 accepted outputs/case, one repeat, no host-tier, no read-depth, no speculative prefetch.
- Only intended difference: `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1` vs `0`.
- Ordering was ON then OFF. Any residual metadata warmth would favor the later OFF control, so the comparison is conservative rather than favorable to ON.

## Main comparison, 96 accepted outputs per arm

| metric | pipeline+parallel OFF | pipeline+parallel ON | ON/OFF |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 6.493313 | 6.894960 | **1.061855x** |
| accepted end-to-end tok/s | 4.195096 | 4.550777 | **1.084785x** |
| process read MiB/output | 114.556715 | 114.556715 | **exactly 1.0x** |
| physical disk read MiB/output | 114.556715 | 114.556715 | **exactly 1.0x** |
| process CPU ms/output | 72.395833 | 75.208333 | **1.038849x** (+2.8125) |
| max process VRAM | 5184 MiB | 5184 MiB | identical |
| final VmRSS/VmHWM | 1,334,730,752 B | 1,339,949,056 B | **+5,218,304 B** |
| logical streamed read bytes | 10,989,158,400 | 10,989,158,400 | exactly equal |

Per-case decode:

| case | OFF tok/s | ON tok/s | exact tokens/content? |
|---|---:|---:|---|
| math | 5.862702 | 6.244978 | yes |
| code | 6.944794 | 7.347002 | yes |

Draft mechanics were identical: `41` accepted draft tokens out of `52` generated (`78.846%`; math `19/27`, code `22/25`). Rejected drafts were never counted as output.

## Mechanism counters

| metric | OFF | ON |
|---|---:|---:|
| pipeline enabled | true | true |
| pinned stage buffers | 2 | 4 |
| parallel-read enabled | false | true |
| parallel tasks | 0 | 6741 |
| parallel-helper read bytes | 0 | 4,583,393,792 |
| helper share of logical streamed bytes | 0% | **41.708%** |
| direct-I/O main-thread wait ms/output | 145.672362 | 126.507010 |
| parallel-read coordination wait ms/output | 0 | 37.216346 |
| pinned upload event sync ms/output | 3.724503 | 7.259959 |
| parallel-helper CPU ms/output | 0 | 4.358034 |

Decode latency improved from `154.005` to `145.033 ms/output` (`-8.971 ms/output`). Main-thread direct-I/O wait decreased by `19.165 ms/output`; the coordination/event-sync counters are overlapping pipeline phases and are not additive wall-time components. CPU rose by `2.8125 ms/output`, consistent with the helper thread costing CPU while still producing a net wall-time win under strict two-core affinity.

## Pacer interaction

Both arms read exactly the same logical bytes (`13,114,443,264` aggregate model-read bytes in the rate ledger). OFF had almost no explicit paced wait (`3.295 ms` total), because serialized reads were naturally at or below the 1.4GB/s cap. ON had `3.288 s` aggregate paced wait: overlap can issue reads fast enough to hit the cap. Therefore the fixed-rate pacer interferes with the ON mechanism more than with OFF, yet ON still wins by `1.0619x` decode and `1.0848x` end-to-end. This validates the owner-handoff assumption **for the owner-shaped 1.4GB/s constraint**. It does not quantify the unpaced magnitude.

## Limitations

- One repeat per arm, two prompts, short n48 generation, cache cold-start included; ordering ON then OFF.
- Text-only lane. The cache3584 vision-fitting classification is coordinator context; this lane did not load mmproj or validate vision.
- Process/disk read bytes are attributed ledger counters, not perfect physical-sector proof.
- `+5.0 MiB` VmHWM/RSS for ON is expected from two extra pinned stage buffers plus helper/clone overhead; no VRAM regression observed.
- nmax1 requires opt-in `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` at ub2; diagnostic, not canonical relaxation.
- T4/Linux/Vulkan only. No RX570/owner-hardware inference. No host-tier/read-depth/speculative prefetch. No unpaced control was run.

## Decision

**Parallel-read assumption validated at fixed 1.4GB/s**: pipeline ON + parallel-read ON improves accepted decode `6.493 -> 6.895 tok/s` (`1.0619x`) and end-to-end `4.195 -> 4.551 tok/s` (`1.0848x`) with exactly unchanged bytes and exact token/content equality. Cost is `+2.8125 ms/output` CPU and `+5.0 MiB` RSS, no measured VRAM regression. Since ON is explicitly throttled by the 1.4GB/s pacer while OFF mostly is not, this is a conservative owner-shaped validation, not an unpaced effect-size estimate.
