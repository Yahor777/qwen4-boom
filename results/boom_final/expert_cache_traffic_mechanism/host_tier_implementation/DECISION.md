# DECISION: opt-in diagnostic host-tier expert cache, cache1024 +512MiB

Статус: **IMPLEMENTATION PASS / exactness PASS / byte-reduction PASS / speed FAIL CLOSED**. Это explicitly opt-in diagnostic через `LLAMA_BOOM_MOE_HOST_TIER_MIB`, не production default. Это T4/Linux/Vulkan diagnostic only, не RX570 inference.

## Implementation and exact inputs

- Immutable owner fallback: `/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`, bytes `19,147,716,088`, sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`.
- Runtime source reference copied as `llama-moe-cache.hosttier.cpp`, sha256 `955162b08b42cf8de99a926abf8665d02209b0dfaba826bd64e943632102bfb1`.
- Built runtime:
  - `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`
  - `libllama.so.1.1.0` sha256 `a3d4ada2eb96eaed134b86cd94f5e44c134dc7c48e13ac178fcb275d432ea5c8`
- The implementation is a per-expert-payload host LRU tier keyed by `(expert tensor, expert index)`. It stores verbatim bytes copied from the GGUF streamed read, no compression, no reorder semantics, no quantization or transformation. On hit the exact cached bytes are copied into the same pinned/unpinned stream stage and uploaded through the normal device upload path.
- Opt-in only: `LLAMA_BOOM_MOE_HOST_TIER_MIB=512`. If unset, capacity is zero and the implementation is disabled. It currently fails closed if `LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1`; therefore this matched measurement uses the default non-parallel streaming path in both arms.
- The copied source file is an exact full reference for the current patched worker runtime, not a minimal upstream patch. It includes prior worker runtime modifications as well as the host-tier delta.

## Exact execution controls

Both arms used nospec `--baseline-only`, production immutable fallback, strict `taskset -c 0,1`, cache1024, `-c 1024 -b 2 -ub 2 -ngl all -t 2 --load-mode dio -cmoe --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 --parallel 1 --no-warmup`, math+code, 48 accepted outputs per case, one repeat. Exact Vulkan controls were enabled (`GGML_VK_BATCH_INVARIANT_MM=1`, `GGML_VK_FORCE_MUL_MAT_VEC_ID=1`, `GGML_VK_FA_FIXED_SPLIT_K=4`) together with the usual streaming/fail-closed/Polaris-like diagnostic env. No MTP/speculation.

Run script: `run_hosttier_cache1024_comparison.sh`.

## Exactness controls

PASS in this bounded sample:

- math token hashes equal: `bee0e3a4ab6b...`
- code token hashes equal: `b034e2ef9be3...`
- math and code content hashes also equal
- total uploaded expert bytes equal exactly in both arms: `23,127,244,800 B`

This validates the diagnostic implementation mechanics for these two greedy controls. It is not broad quality proof.

## Main measurement, 96 accepted outputs per arm

| metric | baseline cache1024 | +512MiB host tier | host/baseline |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 3.141780 | 2.776072 | **0.883598x** |
| accepted end-to-end tok/s | 2.335266 | 2.071245 | **0.886942x** |
| process read MiB/output | 233.947168 | 217.296699 | **0.928828x** |
| physical disk read MiB/output | 233.947168 | 217.296699 | **0.928828x** |
| physical disk write MiB/output | 0.045099 | 0.059435 | +0.014336 |
| process CPU ms/output | 92.708333 | 163.750000 | **1.766292x** |
| max process VRAM, MiB | 2814 | 2814 | 0 |
| final VmRSS/VmHWM | 1,026,326,528 B | 1,591,128,064 B | **+564,801,536 B** |
| final RssAnon | 392,138,752 B | 957,104,128 B | +564,965,376 B |
| logical streamed read bytes | 23,127,244,800 | 21,530,009,600 | **0.930937x** |
| direct-I/O read wait ms/output | 326.412970 | 311.358886 | **0.953880x** |

Per-case decode:

| case | baseline tok/s | host tier tok/s | exact tokens? |
|---|---:|---:|---|
| math | 2.973482 | 2.541384 | yes |
| code | 3.186541 | 2.921545 | yes |

## Host-tier mechanism counters

- capacity `536,870,912 B`; resident payload bytes `536,616,960 B`; entries `795` tensor-payload entries.
- hits `2363`, misses `31,857`; hit rate by count `6.905319%`.
- hit bytes `1,597,235,200`; miss bytes `21,530,009,600`; hit rate by bytes `6.906293%`.
- avoided logical GGUF read bytes: `16.637867 MiB/output`.
- host-tier inserted bytes `21,530,009,600`; evicted bytes `20,993,392,640`; evictions `31,062`.
- host-tier copy time, including insertion copies and hit copies: `70.251712 ms/output`.
- host-hit upload submit CPU time: `0.115755 ms/output`; hit uploaded bytes `16.637867 MiB/output`.
- host-hit upload event/sync cost is not separately attributable because event sync is aggregated with disk-fed uploads.

## Interpretation

The byte mechanism is real but too small and too costly in this implementation:

\[
\text{net critical-path effect} \approx \text{SSD read wait reduction} - \text{host-tier copy/CPU cost}.
\]

Measured here: direct-I/O wait improved by only `326.412970 - 311.358886 = 15.054084 ms/output`, while host-tier copying alone cost `70.251712 ms/output` and total CPU/output rose by `71.041667 ms`. Therefore end-to-end speed became `0.887x` despite a `16.65 MiB/output` physical read reduction.

The measured +512MiB host-tier hit rate is only `6.91%` in this bounded run, much weaker than the earlier oracle-style slope expectation. Likely reasons are cold-start dominance in a short run, simple independent LRU rather than CRF/frequency-aware policy, and per-tensor-payload eviction. This artifact does not prove the oracle slope wrong; it proves this implementable simple diagnostic does not reach it.

The RAM cost is real: +`564,801,536 B` VmHWM/RSS for a nominal 512MiB tier, while VRAM is unchanged. Even before strict mmap/cache attribution, this consumes most of the corrected limited RAM headroom. It cannot be claimed as production-feasible under strict owner RAM.

## Limitations

- Single bounded implementation+measurement loop, one repeat, math+code only, 48 outputs/case, cache1024, short cold-start-heavy run.
- Default non-parallel streaming in both arms because this host-tier implementation currently fails closed with parallel-read. Results are therefore not directly comparable to the prior parallel-read best speed.
- Full host-tier source is provided as an exact reference file, not a minimal clean patch against upstream.
- Host-tier copy time includes both insertion copies and hit copies. The implementation does not yet avoid the insertion memcpy by reading directly into aligned host-tier storage.
- Process/disk counters are attributed ledger counters, not perfect physical device accounting. VmHWM/RSS exclude some strict mmap/cache attribution nuances.
- T4 diagnostic only; no RX570 or owner-hardware inference.

## Decision

**FAIL CLOSED as a speed optimization in this implementation**: exactness passes and physical reads fall `7.12%`, but accepted-output speed regressions to `0.884x` because insertion/hit memcpy CPU cost exceeds the direct-I/O wait saving. **Do not integrate or enable by default.** A future variant would need both materially higher hit rate and a miss path that avoids the extra insertion copy (or overlaps it without violating strict CPU/RAM accounting) before re-testing.
