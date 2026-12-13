# DECISION: denseC integrated blk40 MTP cache4096 pacer sensitivity

Статус: **MEASUREMENT PASS / exactness across rates PASS / pacing materially binding / byte cost remains critical-path**. T4/Linux/Vulkan diagnostic only, не RX570 inference и не production/release claim.

## Inputs and runtime provenance

- Model: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`, bytes `19,200,874,912`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`.
- Integrated blk40 MTP, no external draft.
- Required runtime MTP residency fix applied from coordinator artifact `integrated_mtp_resident_blk40_v9.applied.patch`, sha256 `8a122ee71770aafa1ffe732ba55fcc6980f59267fe8d1d64c5076a090fcd1c57`. Without it, the first server attempt failed closed: streamed trunk experts require a nonzero MoE cache in the zero-cache MTP draft context. The failed pre-fix attempt is preserved in `raw_failed_before_mtp_resident_fix/` and is not measurement evidence.
- Runtime after rebuild: `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; `libllama.so.1.1.0` sha256 `ec20f8329d90a4c5c026de4c1f2d9873b721ecd86c89a1bd2aac3f3c97c39dfb`.
- Harness was minimally extended for integrated MTP (`--integrated-mtp`, `nmax1-only`) and env provenance recording; no production/runtime default changed.

## Exact execution shape

Both arms: denseC integrated blk40 MTP, cache4096, `draft-mtp nmax1/nmin1/pmin0`, strict `taskset -c 0,1`, `t2/b2/ub2`, parallel-read on, stats-nohash on, `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` because ub2 cannot otherwise verify even nmax1, math+code, 48 accepted outputs/case, one repeat, no host-tier, no read-depth, no external draft, no speculation beyond integrated nmax1. Exact Vulkan diagnostic controls remained enabled. `LLAMA_BOOM_IO_MAX_BPS` was the only intended difference: `800000000` vs `1400000000` B/s. The control is a centralized paced model-read path, not an expert-only limiter; startup/non-expert reads are paced too.

## Main comparison, 96 accepted outputs per arm

| metric | 0.8 GB/s pacer | 1.4 GB/s pacer | 1.4/0.8 |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 6.350169 | 7.245833 | **1.141046x** |
| accepted end-to-end tok/s | 4.024958 | 4.698328 | **1.167299x** |
| process read MiB/output | 105.454123 | 105.454123 | **exactly 1.0x** |
| physical disk read MiB/output | 105.454123 | 105.454123 | **exactly 1.0x** |
| disk write MiB/output | 0.126123 | 0.024875 | -0.101248, small noise |
| process CPU ms/output | 78.437500 | 72.708333 | **0.926959x** |
| max process VRAM | 5694 MiB | 5694 MiB | identical |
| headroom to 6GiB process VRAM | 450 MiB | 450 MiB | identical |
| final VmRSS/VmHWM | 1,336,893,440 B | 1,336,840,192 B | -53,248 B |
| aggregate paced wait ms/output* | 62.303484 | 30.900105 | **0.495961x** |
| logical streamed read bytes | 10,115,973,120 | 10,115,973,120 | exactly equal |

\* Rate-ledger paced wait is aggregate over server lifetime including model-load/prompt activity, so it is not a pure steady-state decode-only attribution. It is still a matched same-shape sensitivity counter.

Per-case decode:

| case | 0.8 GB/s tok/s | 1.4 GB/s tok/s | exact tokens/content across rates? |
|---|---:|---:|---|
| math | 5.619986 | 6.433196 | yes |
| code | 6.958119 | 7.908280 | yes |

Draft mechanics were identical: `41` accepted draft tokens out of `52` generated (`78.846%` aggregate acceptance; math `19/27`, code `22/25`). Rejected drafts were never counted as output; throughput above uses only final accepted completion tokens.

## Streamed-I/O timing counters

| metric | 0.8 GB/s | 1.4 GB/s | delta |
|---|---:|---:|---:|
| direct-I/O read wait main thread ms/output | 148.028557 | 121.858304 | **-26.170253** |
| parallel-read wait ms/output | 54.888713 | 34.788920 | **-20.099793** |
| pinned upload event sync ms/output | 7.377678 | 6.997175 | -0.380503 |

Because process/disk/logical bytes are exactly identical, these differences are pure pacing/timing effects, not byte-count or expert-selection changes.

## Interpretation

Decode latency per accepted output was `157.476 ms` at 0.8GB/s and `138.010 ms` at 1.4GB/s. The theoretical serialized read time of the measured `105.454 MB/output` is:

\[
105.454/0.8 = 131.818\ \text{ms/output at 0.8GB/s}
\]

\[
105.454/1.4 = 75.324\ \text{ms/output at 1.4GB/s}
\]

Thus the 0.8GB/s cap is close to the whole decode latency and is materially binding even with parallel-read overlap. At 1.4GB/s there is more scheduling slack, but the measured direct-I/O wait is still `121.858 ms/output`, close to the `138.010 ms/output` decode latency. The 1.75x cap increase produced only `1.141x` decode and `1.167x` end-to-end speedup, so the workload is not a simple fully serialized pacer-only system; overlap, compute, synchronization and prompt/decode gaps remain. Nevertheless, the large matched timing shift at exactly unchanged bytes proves that pacing/read bandwidth is a real critical-path component, not incidental noise.

The existing coordinator unrestrained cache4096 nmax1 diagnostic reported about `8.24` accepted tok/s. This lane deliberately did not duplicate an unpaced control. The 1.4GB/s result `7.246` is consistent with residual rate sensitivity and/or single-run variance, but no exact unpaced attribution is claimed here.

## Limitations

- One repeat per rate, two prompts, short n48 generation, cache cold-start included; ordering was 0.8 then 1.4GB/s.
- Rate-ledger totals include startup/model-load activity; they are matched sensitivity counters, not pure decode-only pacing time.
- Process/disk read bytes are attributed ledger counters, not perfect physical-sector proof. Tiny disk-write differences are treated as noise.
- No no-spec baseline was run in this lane; exactness claim is exact equality across the two paced rates. Coordinator's prior artifact separately reported exact nmax1-vs-nospec tokens for the same model shape.
- nmax1 requires opt-in `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` at ub2; this is diagnostic, not canonical relaxation.
- T4/Linux/Vulkan only. No RX570/owner-hardware inference. Cache4096 memory headroom in this short no-vision shape does not prove long-context/vision/concurrent production fit.

## Decision

**Pacer sensitivity PASS and material**: increasing the exact runtime cap from 0.8 to 1.4GB/s improves accepted decode `6.350 -> 7.246 tok/s` (`1.141x`) at exactly unchanged `105.454 MiB/output` read bytes and identical token arrays. **Byte cost remains critical**: even at the owner-shaped 1.4GB/s cap, measured expert/read traffic is large enough that serialized read time is at least `75.3ms/output` and observed direct-I/O wait is `121.9ms/output`. Therefore owner A/B should treat both rate pacing and byte reduction as coupled critical-path variables; parallel-read overlap alone does not remove the byte floor.
