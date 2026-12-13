# DECISION: denseC-splithead joint vs immutable owner fallback, cache3072 nospec

Статус: **CORRECTED OWNER-FALLBACK CONTROL / diagnostic speed-positive, но не production proof**. Это исправляет baseline mismatch предыдущего artifact `results/boom_final/densec_joint_cache3072_critical_path/`: тот результат теперь valid only as denseC-vs-`release-20261212-a` finalcandidate и является **non-owner-control**. Это не RX570 proof и не quality proof.

## Exact input provenance

- Immutable owner operational fallback: `/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`
  - bytes `19,147,716,088`
  - sha256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`
  - local file already existed and was verified byte-identical to release `boom-final-20261212-c`; no reconstruction needed.
  - release manifest copied as `ownerfallback-release-manifest.json`, sha256 `62f99d00682bdc89ab34dac8c4332d2d86bc1704e975778941b2e0ae7d0a309a`.
- denseC integrated joint: `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`
  - bytes `19,200,874,912`
  - sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`
- Runtime binaries for both arms identical:
  - `llama-server` sha256 `16560d3c6c9376e211161a6fe004c90248840ac1d1307bd5039b0d5d561e2445`
  - `libllama.so.1.1.0` sha256 `1a2ce5754169d2abc14160fe9158a80069fc7f5af137fb7fe34608fe51dbddd4`
  - note: this lib contains the paused opt-in host-tier implementation, but `LLAMA_BOOM_MOE_HOST_TIER_MIB` was unset and stats confirm `host_tier_enabled=false` in both arms.

## Exact execution controls

Harness: `run_streaming_external_mtp_probe.py --baseline-only`; speculation disabled. Both arms used cache3072, strict `taskset -c 0,1`, `t2/b2/ub2`, parallel-read diagnostic, production streaming env and exact Vulkan controls:

```text
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1
LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1
LLAMA_BOOM_STREAM_EXPERTS=1
LLAMA_BOOM_IO_FAIL_CLOSED=1
LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1
LLAMA_SERVER_SPEC_ADAPTIVE=0
LLAMA_BOOM_SPEC_DIAG=1
LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM=1
GGML_VK_BATCH_INVARIANT_MM=1
GGML_VK_FORCE_MUL_MAT_VEC_ID=1
GGML_VK_FA_FIXED_SPLIT_K=4
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1
GGML_VK_DISABLE_COOPMAT=1
GGML_VK_DISABLE_COOPMAT2=1
GGML_VK_DISABLE_BFLOAT16=1
GGML_VK_DISABLE_F16=1
```

Command template:

```bash
taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
  --baseline-only --model "$model" --outdir "$OUT/$label" \
  --moe-cache-mib 3072 --n-predict 48 --repeats 1 --cases math,code \
  --threads 2 --batch 2 --ubatch 2 --stream-stats --extra-server-arg=--no-warmup
```

## Main matched result, 96 accepted outputs per arm

| metric | owner fallback | denseC integrated joint | denseC/fallback |
|---|---:|---:|---:|
| accepted decode tok/s, server-weighted | 6.279418 | 6.766733 | **1.077605x** |
| accepted end-to-end tok/s | 4.484619 | 4.876439 | **1.087370x** |
| process read MiB/output | 115.486827 | 115.247280 | **0.997926x** |
| direct-I/O read wait ms/output | 130.203252 | 117.353566 | **0.901311x** |
| process CPU ms/output | 77.500000 | 73.854167 | **0.952957x** |
| max process VRAM, MiB | 4862 | 4621 | **-241 MiB** |
| final VmHWM | 1,028,452,352 B | 1,028,653,056 B | +200,704 B |

Per-case rows:

| case | owner decode tok/s | denseC decode tok/s | owner MiB/output | denseC MiB/output | exact token hash? |
|---|---:|---:|---:|---:|---|
| math | 6.015852 | 6.478922 | 125.040032 | 125.519093 | yes |
| code | 6.287333 | 6.779407 | 105.933621 | 104.975467 | yes |

Observed exact output control in this bounded sample: both math and code token hashes **and** content hashes match exactly:

- math tokens `bee0e3a4ab6b132088f3d42c58287a3c291abd90f705d1619c5d76202f4b5a7c`
- code tokens `b034e2ef9be3af48ea5b7a89e1a198a1e0fe6cef994e01b47f9aede16b00b10d`

This is only a two-prompt greedy output equality observation, not quality equivalence and not proof of universal exactness.

## Stream/cache facts

- owner fallback: cache hits `29472`, misses `8703`, logical streamed read `11,763,671,040 B`, process+disk read `11,086,735,360 B` over the measured decode windows.
- denseC joint: cache hits `29482`, misses `8686`, logical streamed read `11,740,692,480 B`, process+disk read `11,063,738,880 B`.
- denseC direct-I/O primary read plus parallel wait is lower in this run (`130.203 -> 117.354 ms/output`), while bytes/output are nearly unchanged. This suggests better overlap/compute headroom rather than a material streamed-byte reduction.

## Interpretation

1. The earlier denseC negative conclusion was caused by a non-owner baseline and must not be used for candidate selection.
2. Against the exact immutable owner fallback, denseC integrated joint is diagnostically speed-positive in this bounded cache3072 nospec control: `+7.76%` accepted decode and `+8.74%` end-to-end, with `-241 MiB` process VRAM and essentially unchanged streamed bytes/output.
3. The result is a single bounded repeat. Prior cache3072 repeat variance is large enough that the exact magnitude is uncertain, but the direction is supported by lower read wait and lower CPU/output in the same run.
4. This measurement does not validate integrated MTP. In nospec, blk40/NextN tensors are unused; the comparison is denseC integrated trunk packaging/runtime behavior as-loaded.
5. This does not evaluate the stripped denseC-noNextn artifact and does not prove output-head kernel-stage gains; no Vulkan perf profile was rerun in this corrected bounded loop.

## Limitations

- Tesla T4/Linux/Vulkan diagnostic only; no RX570 inference.
- Two prompt types, one repeat, 48 accepted outputs per case; no long-context/multilingual/vision quality claim.
- Token/content equality here is an observed control, not evidence of broad quality equivalence.
- Runtime includes disabled host-tier diagnostic code; stats confirm host tier off. Both arms use identical runtime.
- Process read/disk read are attributed counters, not a complete physical device ledger. VmHWM is not strict inclusive mmap/cache RAM accounting. `max process VRAM` is process attribution, not full device/driver attribution.

## Decision

**PASS as a corrected bounded diagnostic**: denseC integrated trunk is speed-positive versus the exact immutable owner fallback under cache3072 nospec strict controls. **INCONCLUSIVE for production/candidate selection** until repeated and evaluated together with quality/package/stripped-noNextn constraints. The previous denseC-vs-finalnegative artifact is **baseline-mismatched/non-owner-control** and must not drive rejection.
