# DECISION: owner fallback vs denseC integrated trunk at cache4096

Статус: **corrected measurement COMPLETE / cache4096 slope POSITIVE / denseC incremental speed INCONCLUSIVE**. T4/Linux/Vulkan diagnostic only; это не RX570 proof и не production pass. MTP/speculation отключены, host-tier не использовался.

## Inputs and correction provenance

- Immutable owner fallback: `/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`, bytes `19,147,716,088`, sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`.
- denseC integrated trunk candidate: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`, bytes `19,200,874,912`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`. Integrated MTP was present in the artifact but unused because nospec was enforced.
- Runtime: `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`; `libllama.so.1.1.0` sha256 `a3d4ada2eb96eaed134b86cd94f5e44c134dc7c48e13ac178fcb275d432ea5c8`.
- Coordinator no-hash patch saved as `stream_stats_nohash_fix.coordinator.patch`, sha256 `80c8730722a8cebd767a966741416c3bf9cd1a1d8f8d35d547b3512acfcceb3f`.
- This worker runtime already contained a semantically equivalent `LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH` implementation before the first cache4096 attempt, so the exact coordinator patch could not apply as a new textual delta. Corrected-run evidence: `stream_hash_enabled=false`, `stream_upload_hash_bytes=0`, and hash timer cost only `0.00838/0.00849 ms/output` for fallback/denseC. Thus the first preverification run was not byte-by-byte-hash contaminated, but it is superseded by the corrected verification runs and retained separately under `raw_preverification_nohash_already_disabled/`.

## Execution shape

Primary corrected arms: stats enabled with `LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1`, parallel-read enabled, strict `taskset -c 0,1`, cache4096, nospec baseline-only, math+code, 48 accepted outputs/case, one repeat, `-c 1024 -b 2 -ub 2 -ngl all -t 2 --load-mode dio -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.0 --parallel 1 --no-warmup`.

Additional cheap controls: same shape without `--stream-stats`, to record production-shaped absolute speed. A background VRAM guard was active with abort threshold `6144 MiB`; no abort occurred.

## VRAM gate diagnostic

| arm | max process VRAM | headroom to 6GiB |
|---|---:|---:|
| owner fallback cache4096 | `5885 MiB` | `259 MiB` |
| denseC cache4096 | `5644 MiB` | `500 MiB` |

Both are below the 6GiB memory-size diagnostic threshold, and both leave more than 100MiB headroom. Fallback is tight: any extra device/runtime buffer requirement above `259MiB` would exceed the memory-size budget. denseC adds `241MiB` of process-VRAM headroom. This is only process VRAM attribution on T4, not owner-device proof.

## Corrected stats-nohash cache4096 comparison, 96 accepted outputs/arm

| metric | owner fallback | denseC integrated trunk | denseC/fallback |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 7.372337 | 7.818333 | **1.060496x** |
| accepted end-to-end tok/s | 5.117226 | 5.509231 | **1.076605x** |
| process+physical read MiB/output | 96.858933 | 96.929376 | **1.000727x** |
| process CPU ms/output | 72.187500 | 70.416667 | **0.975469x** |
| direct-I/O read wait ms/output | 111.416837 | 101.848375 | **0.914120x** |
| parallel-read wait ms/output | 14.743240 | 11.732058 | lower for denseC |
| max process VRAM MiB | 5885 | 5644 | **-241 MiB** |
| final VmHWM | 1,028,440,064 B | 1,028,624,384 B | +184,320 B |

Per-case decode: fallback math/code `6.851709/7.627333`; denseC math/code `7.302699/8.044013`. Token and content hashes matched exactly for math+code in this bounded sample (`bee0e3a4...`, `b034e2ef...`). Because these are different model weights, this is not broad quality equivalence proof.

## Production-shaped no-stats control

| metric | owner fallback no-stats | denseC no-stats | denseC/fallback |
|---|---:|---:|---:|
| accepted decode tok/s | 7.311343 | 7.333596 | **1.003044x** |
| accepted end-to-end tok/s | 5.092178 | 5.103874 | **1.002297x** |
| process read MiB/output | 96.858933 | 96.929376 | 1.000727x |
| max process VRAM MiB | 5885 | 5644 | -241 MiB |

The stats-nohash/no-stats decode ratio is `1.008342x` for fallback but `1.066098x` for denseC. Instrumentation cannot legitimately make denseC `6.6%` faster; therefore run-order/thermal/I/O variance or instrumentation interaction is material. Consequently the `1.0605x` corrected-stats denseC advantage is **not robust enough to claim as a real speedup**. The robust claims are the cache4096 byte/slope behavior and VRAM headroom, not denseC incremental speed.

## Cache3072 -> cache4096 joint scaling

Using the corrected owner-fallback cache3072 artifact and the corrected cache4096 stats-nohash runs:

| model | decode3072 -> decode4096 | ratio | read MiB/output3072 -> 4096 | ratio | VRAM3072 -> 4096 |
|---|---:|---:|---:|---:|---:|
| owner fallback | 6.279418 -> 7.372337 | **1.174048x** | 115.486827 -> 96.858933 | **0.838701x** | 4862 -> 5885 MiB |
| denseC | 6.766733 -> 7.818333 | **1.155407x** | 115.247280 -> 96.929376 | **0.841056x** | 4621 -> 5644 MiB |

Joint interpretation:

- The cache4096 gain does **not** collapse for denseC; both models gain about `15.5-17.4%` decode in the same-instrumentation comparison and reduce read bytes by about `15.9-16.1%`.
- Byte scaling is almost identical (`0.838701x` vs `0.841056x`), so denseC does not materially change streamed-expert bytes or cache interaction.
- denseC/fallback decode advantage in same-instrumentation stats-nohash measurements shrinks slightly from `1.077605x` at cache3072 to `1.060496x` at cache4096, but the no-stats cache4096 control is only `1.003044x`; therefore the denseC incremental speed trend is inconclusive.
- The clearest denseC benefit remains memory headroom, not steady-state byte reduction: `-241MiB` process VRAM at both cache sizes.

## Limitations

- One bounded repeat per arm; run-order/thermal/I/O variance is demonstrably material.
- Short math+code sample, 48 outputs/case, cache cold-start included; not broad quality or long-context evidence.
- Stats instrumentation is no-hash corrected but still not zero-overhead; no-stats controls are single-run references.
- Process VRAM/RSS are attributed ledger counters, not complete owner-device memory proof. T4 is not RX570.
- denseC artifact includes integrated MTP tensors, but they were unused in nospec; no speculative/MTP claim.
- Exact-token equality in this bounded sample must not be generalized to quality equality across different weights.

## Decision

**cache4096 slope: PASS diagnostically** — increasing cache3072 to cache4096 reduces read bytes to ~`0.84x` and increases same-instrumentation decode by ~`1.16-1.17x` for both trunk variants, at the cost of about `+1023MiB` process VRAM.

**denseC incremental speed: INCONCLUSIVE** — corrected stats-nohash says `1.0605x`, but production-shaped no-stats control says only `1.0030x`; single-repeat variance/instrumentation interaction prevents a real speed claim. **denseC memory-headroom benefit: PASS diagnostically** (`-241MiB` process VRAM, `500MiB` vs `259MiB` headroom under the 6GiB memory-size threshold). No RX570 or owner-hardware inference.
