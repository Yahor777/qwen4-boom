# Owner/ChatGPT denseC-noNextn diagnostic handoff — 2026-12-13

Pinned script/runtime-integration commit for this handoff: `6f2056d82e6a052aa6af712cd5f06a270eeb7ee6` in PR65. Use that exact commit for `download.ps1`, `build.ps1`, `windows_server_benchmark.py`, and `windows_simple_vision_probe.py` unless a later handoff explicitly supersedes it. Later PR65 commits may be evidence-only.

Status: **best measured package/VRAM/T4-speed diagnostic candidate, not RELEASE_GO and not an owner-hardware result**. The corrected immutable-owner-fallback comparison is diagnostically positive, but owner RX570 A/B is still required. Preserve the immutable fallback release `boom-final-20261212-c` and `E:\Qwen4-Boom-Today.cmd` unchanged. Do not overwrite existing model/runtime files.

## Exact artifact

Release: `boom-densec-joint-20261213`

Model: `Qwen4-Boom-denseC-splithead-noNextn.gguf`

- size: `18,895,140,416` bytes
- sha256: `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`
- mmproj: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete package: `19,509,334,944` bytes; headroom under 20e9: `490,665,056` bytes
- manifest asset: `manifest-nonextn.json`
- manifest sha256: `d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb`

Provenance: derived from the verified integrated artifact sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471` by removing exactly 29 `blk.40` NextN tensors. Verification artifact sha256 `8e4f16f75a6f58f3409b1aad33bf18e0e19c4f8e6db195c0664099c4b06a165b`: all 843 retained tensor payloads are byte-identical; the stripped artifact loads; deterministic first six output tokens exactly match integrated nospec `[271,760,6511,314,9338,369]`.

Runtime boundary: removing NextN is **not** a runtime speed or memory optimization in nospec mode, because the integrated artifact already skipped `blk.40` when MTP was disabled. The gain is package bytes and a simpler first owner A/B. Important correction: final low-perturbation repeat/paced evidence demotes integrated MTP. It is exact only under exact CPU kernel controls and in narrow paired probes, while broader strongest-controls Vulkan validation is **not bit-exact**; it is also not owner-recommended for speed: cache3584 is neutral, cache4096 unpaced is positive, and cache4096 paced to 1.4GB/s is slower (`0.942354x` decode, `0.913548x` end-to-end) because bytes/accepted token still increase `1.039317x`. Treat MTP only as an optional low-priority diagnostic after the primary noNextn/fallback comparison; denseC-noNextn nospec remains the primary candidate. Quality position: same denseC trunk as the measured diagnostic; indistinguishable from production q3d6 within the measured downstream noise, but **not BF16-noninferiority proof**.

## Download candidate without touching fallback

Use a separate directory. PR65 `download.ps1` now accepts `-ManifestAssetName`; use exactly:

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the checked-out qwen4-boom repo
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest-nonextn.json `
  -ManifestSha256 d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb
```

Expected final file:

```text
E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf
sha256 2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed
```

The script verifies every part and assembled file. If it reports a missing asset, the release upload is still incomplete; do not substitute another model.

## Build exact diagnostic runtime

Use a separate worktree/build directory so the working fallback runtime is untouched:

Windows script correction: canonical `.ps1` files were parse-checked with real PowerShell parser after fixing `$path:` scoped-variable ambiguities; all 20 scripts PASS.

```powershell
cd E:\qwen4-boom-assistant\repo
powershell -ExecutionPolicy Bypass -File .\build.ps1 `
  -LlamaCppDir E:\qwen4-boom-llama.cpp-v13-worktree `
  -BuildDir E:\qwen4-boom-llama.cpp-build-v13 `
  -AdditionalPatchPath .\runtime\boom_final\patches\llama-pr65-io-vkalloc-expertpipe-qd2-splithead-vulkanexact-mtpub-parout-mtpres-rollup-v13.patch `
  -ExpectedAdditionalPatchSha256 3d990dee02b592f996fc0596ee7f56bb173dd8e1688889c75d1cc7346537eb69 `
  -AdditionalTreeManifestPath .\runtime\boom_final\patches\IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_VULKANEXACT_MTPUB_PAROUT_MTPRES_RUNTIME_TREE_MANIFEST_V13.json `
  -ExpectedAdditionalTreeManifestSha256 d456e7f819912e1aee1d9b0f8e764dae57b3177cdf5d9ea15eca8efca3d341a0 `
  -Clean
```

v13 is v10 plus three small reviewed runtime additions: default-off opt-in equal-ubatch relaxation needed only for integrated draft-MTP at `ub2`; parallel output-reserve sizing fix for valid slots>batch serving shapes; resident blk40 expert loading required for integrated draft-MTP streaming. Without `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` equal-ubatch behavior remains strict; resident blk40 affects memory only when integrated MTP is actually enabled.

For exact-controls A/B, set these in the same PowerShell before benchmark commands:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
# required to reproduce the measured best runtime shape; benchmark script does not set these itself:
# direct cache3584 same-model control: parallel-read ON was 1.061855x accepted decode vs OFF with unchanged bytes:
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
# LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM is not implemented in v13; do not rely on it
```

## Short guarded cache1024 A/B at 800 MB/s

Run candidate and fallback with identical settings. No MTP flag. No vision in this first test. Bounded: 3 prompts x 1 repeat x 64 tokens, timeout 420 seconds.

Before every invocation verify that no stale server remains: `Get-Process llama-server -ErrorAction SilentlyContinue` must be empty. Do not kill an unrelated owner process; if a benchmark child remains, stop that exact process before measuring. `/health` does not identify which model is loaded, so a stale server can silently invalidate the A/B. Ports below are distinct per invocation.

Candidate:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\nonextn-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\candidate_cache1024_800.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\candidate_cache1024_800.io.json `
  --request-timeout 420
```

Fallback control (same runtime, original immutable model; adjust path if needed):

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\fallback_cache1024_800.json `
  --port 9972 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\fallback_cache1024_800.io.json `
  --request-timeout 420
```

Only after both cache1024/800 MB/s runs finish within guard limits, repeat the same pair with `--io-max-bps 1400000000` and distinct output filenames. Do not run unbounded 1800-second jobs. Do not test cache2048 until cache1024 memory/headroom is proven.

## cache2048 next step now justified by owner cache1024 headroom

Owner cache1024 measurement already provides the required headroom proof for one bounded cache2048 step: measured device delta `2,969,415,680B` (`2.765GiB`). A 1024MiB larger expert cache adds exactly `1,073,741,824B` of device-resident cache capacity, projecting about `4,043,157,504B` (`3.765GiB`) before other variation. This is `2,399,293,440B` (`2.234GiB`) below the `6GiB` model-VRAM cap. This arithmetic does not prove Windows driver behavior, vision, long context, or concurrency; it only justifies the next short single-request diagnostic.

Use the same environment variables and settings as cache1024. Run candidate first, then fallback, each bounded to 3 prompts x 1 repeat x 64 tokens at 800MB/s. Stop if the guard trips, process VRAM exceeds expectation materially, generation is broken, or physical disk pacing exceeds the cap.

Candidate cache2048:

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\candidate_cache2048_800.json `
  --port 9973 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 2048 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\candidate_cache2048_800.io.json `
  --request-timeout 420
```

Fallback cache2048 control:

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\fallback_cache2048_800.json `
  --port 9974 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 2048 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\fallback_cache2048_800.io.json `
  --request-timeout 420
```

Decision rule: cache2048 is useful only if accepted end-to-end/decode speed improves or stays equal while bytes/output falls or stays equal, with sane prompt outputs and guard-compliant memory. Exact hash equality between candidate and fallback is **not** required because the weights differ; record hashes and semantic correctness instead. Exact equality is required only when comparing the same model/profile across repeated runs or when evaluating an exactness claim. If it is neutral/worse, keep cache1024 as the owner baseline. If cache2048 passes and measured VRAM still has clear headroom, proceed to the high-cache noNextn profiles below: cache3584 is the vision-memory profile and cache4096 is text-only; measure vision-inclusive memory separately.

KV note from the quality oracle: q8_0K/f16V is quality-neutral in the bounded teacher-forced comparison and remains the recommended first owner diagnostic. q8_0/q8_0 saves about47% attention KV bytes versus f16/f16 but has a minor Polish-tail quality caveat and does not solve strict128K memory arithmetic; treat it only as a later memory-gated experimental arm, not the first A/B.



## Optional low-priority arm: integrated MTP diagnostic (not recommended as a speed candidate)

Final coordinator decision after repeat/paced measurement: **do not use integrated MTP as the default owner candidate**. It is bit-exact only under exact CPU kernel controls and in narrow bounded probes; broader strongest-controls Vulkan validation is not bit-exact. It is also not a byte or owner-bandwidth speed lever:

- cache3584 unpaced: paired decode ratio `1.000164x` (noise/neutral), end-to-end `0.975995x`, bytes/accepted output `1.043586x`;
- cache4096 unpaced text-only: paired decode ratio `1.126798x`, end-to-end `1.097137x`, bytes/accepted output `1.039317x`;
- cache4096 paced to owner-relevant 1.4GB/s: paired decode ratio `0.942354x` (`7.269291 -> 6.850500 tok/s`), end-to-end `0.913548x`, bytes/accepted output still `1.039317x`; token/content hashes matched in that narrow paired probe, but this does not generalize to bit-exact Vulkan behavior.

Thus the earlier unpaced cache4096 positive does not survive the disk cap. At 800MB/s expect the same or worse, not better. MTP may be run only as a low-priority research diagnostic after the primary noNextn/fallback A/B completes; on Vulkan it must be treated as approximate/non-bit-exact, not as exactness proof. Use the corrected addendum `results/boom_final/qsa_packed_1797112337/OWNER_MTP_AB_HANDOFF_ADDENDUM_DRAFT.md` sha256 `cca721e80b4d16efeed4febd102dd604825b2c4102d9a801d6376b5f72107838`; do not use the older optimistic inline instructions as a recommendation.

## High-cache noNextn staging (primary candidate)

After cache1024 and cache2048 pass memory/headroom, continue the **nospec noNextn** candidate rather than MTP:

1. cache3584 mmproj-load memory profile (**not a vision-encode test**): Linux/T4 memory from an actual simple image probe for this noNextn+q8-mmproj shape was `5787MiB`, leaving `357MiB` under the 6GiB gate. This is not RX570 proof.

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --mmproj E:\qwen4-boom-nonextn-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\candidate_cache3584_vision_800.json `
  --port 9975 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 3584 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\candidate_cache3584_vision_800.io.json `
  --request-timeout 420
```

Important limitation: the command above only measures **mmproj-load memory**. `windows_server_benchmark.py` sends text-only prompts and has no image/mtmd codepath, so it never performs vision encode. Do not interpret a passing run as proof that owner vision fits or works; the `5787MiB` figure came from a separate Linux/T4 probe that actually submitted an image.

For actual bounded vision encode/memory validation, run this separate probe only after the mmproj-load command passes. It uses the tracked blue test image, requires the answer to contain `blue`, and is bounded to one image plus 64 output tokens:

```powershell
python .\runtime\boom_final\tools\windows_simple_vision_probe.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --mmproj E:\qwen4-boom-nonextn-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf `
  --image .\results\boom_final\vision-test.png `
  --expect-substring blue `
  --output E:\qwen4-boom-assistant\nonextn-ab\candidate_cache3584_visionprobe_800.json `
  --port 9981 --threads 4 --affinity 0,1,2,3 --context 1024 `
  --max-tokens 64 --moe-cache-mib 3584 --moe-cache-cpu-share 0.0 `
  --batch 2 --micro-batch 2 --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\candidate_cache3584_visionprobe_800.io.json `
  --request-timeout 300
```

Linux/T4 validation of this exact harness passed with correct blue-image content and peak process GPU memory `6,068,109,312B` (`5787MiB`), matching the earlier simple vision memory point. This is still not RX570 proof.

2. cache4096 text-only profile: **do not add mmproj**. Linux/T4 cache4096 nospec text used `5644MiB` process VRAM in the repeat probe. Do not use GPU-mmproj cache4096 as a vision profile: even noNextn/nospec measured `6298MiB` with q8 mmproj and `6161MiB` with diagnostic q3 mmproj, both over the6GiB gate.

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\nonextn-ab\candidate_cache4096_text_800.json `
  --port 9976 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 4096 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\candidate_cache4096_text_800.io.json `
  --request-timeout 420
```

3. Keep `--io-max-bps 800000000` first, then repeat only the useful profile at `--io-max-bps 1400000000` with distinct output/ledger filenames and fresh unused ports. Stop on guard violations, stale-server suspicion, broken generation, or memory above projection.

## Concurrency diagnostic boundary

The latest v13 strict-shape Linux/T4 probe validates the output-reserve fix functionally: denseC-noNextn at `parallel10/b2/ub2/cache1024` starts successfully and completes 10/10 independent short requests. It is not strict performance evidence: 94 accepted completion tokens in 97.214s wall (`0.967` aggregate accepted tok/s), RSS peak `2,228,994,048B` (over 2GiB), and VRAM peak `3225MiB` in a cache1024/no-vision shape. Keep owner A/B single-request `b2/ub2` unchanged. Do not present concurrency as passing the strict gate.

## Published-candidate quality validation boundary

Final exact-artifact validation artifact sha256 `b605fdd492f90f4ceb0bea4b67bba94b866cbfc819947ba0a8f9208523fc34d7` closes the published-candidate evidence gap. Under chat-template greedy validation with strongest exact Vulkan controls, the exact published noNextn candidate is usability-equivalent to the immutable fallback: math and JSON outputs are byte-identical and correct; RU/PL are correct-language correct-content in both; code is valid Python in both; EN is correct in both, although fallback final content is empty at max_tokens256 because reasoning consumed the budget. Real mtmd vision passes 6/6 for both models across red/blue/circle/digit7/cat/rightblue. Raw `/completion` is out-of-distribution for this instruct/vision model and showed prompt-echo loops/math derailment, so do not use raw completion as a usability judgment. This evidence is cloud T4, single-seed, short-generation semantic validation only: not RX570 proof, not owner-shape speed evidence, not long-context/concurrency proof, and not BF16 noninferiority.

## Decision rule and hard boundaries

Report exact status, accepted output tokens/s end-to-end and server decode, RSS/private bytes, GPU dedicated bytes, process and physical disk bytes per request, startup seconds, content hashes, and server command. Candidate is useful only if generation is sane and speed/memory are not worse than fallback at matched settings. Corrected Linux/T4 evidence is diagnostically positive but not target proof: denseC accepted decode was 1.077605x the immutable owner fallback, end-to-end 1.087370x, process read/output 0.997926x, direct-I/O read wait 0.901311x, process VRAM -241MiB, with exact math/code token/content hashes in the two-prompt control; owner measurement still decides.

Do not interpret the diagnostic as release evidence:

- cloud/T4/Linux measurements are not RX570/Windows proof;
- q8_0 K / f16 V is a short owner diagnostic setting, not production-lossless quality evidence;
- no strict 100 tok/s, <=2GiB RAM, <=6GiB VRAM, long-context, production-shape concurrency, vision-quality or BF16-noninferiority claim exists; Linux/T4 simple red/blue vision smoke and the strict-shape v13 `parallel10/b2/ub2` functional probe passed, but concurrency performance/RAM remain far from gate and these are not owner-target measurements;
- production still stores full attention K/V rows; compress_ratio4 affects indexer scoring/selection rather than eliminating those rows. Lossless KV+indexer memory is about 2.89GiB at 128K for one request and far beyond cap at 1M or 10x concurrency, so no strict long-context claim exists; exact startup/owner measurements are still required.
