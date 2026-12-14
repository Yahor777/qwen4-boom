# Owner/ChatGPT denseC-noNextn diagnostic handoff — 2026-12-13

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

Runtime boundary: removing NextN is **not** a runtime speed or memory optimization in nospec mode, because the integrated artifact already skipped `blk.40` when MTP was disabled. The gain is package bytes and a simpler first owner A/B. Important correction: newer corrected no-hash T4 evidence shows integrated MTP nmax1 can be diagnostically speed-positive (`~1.06x`) rather than speed-negative, but it costs package bytes/RAM/VRAM and more read bytes; treat it as a separate experimental arm after the primary noNextn/fallback comparison, not as a default. Quality position: same denseC trunk as the measured diagnostic; indistinguishable from production q3d6 within the measured downstream noise, but **not BF16-noninferiority proof**.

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
$env:LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM='1'
```

## Short guarded cache1024 A/B at 800 MB/s

Run candidate and fallback with identical settings. No MTP flag. No vision in this first test. Bounded: 3 prompts x 1 repeat x 64 tokens, timeout 420 seconds.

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
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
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
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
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
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 2048 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\nonextn-ab\fallback_cache2048_800.io.json `
  --request-timeout 420
```

Decision rule: cache2048 is useful only if accepted end-to-end/decode speed improves or stays equal while bytes/output falls or stays equal, with exact same prompt outputs and guard-compliant memory. If it is neutral/worse, keep cache1024 as the owner baseline. Do not jump to cache3072/3584 unless cache2048 passes and measured VRAM still has clear headroom; cache3072/3584 are primarily relevant to the optional integrated-MTP arm and vision-inclusive memory must be measured separately.

KV note from the quality oracle: q8_0K/f16V is quality-neutral in the bounded teacher-forced comparison and remains the recommended first owner diagnostic. q8_0/q8_0 saves about47% attention KV bytes versus f16/f16 but has a minor Polish-tail quality caveat and does not solve strict128K memory arithmetic; treat it only as a later memory-gated experimental arm, not the first A/B.



## Optional second arm: integrated MTP diagnostic (run only after primary noNextn/fallback A/B)

Corrected Linux/T4 stats-nohash diagnostic, not RX570 proof: integrated `draft-mtp` fixed nmax1 was exact vs nospec on the two bounded math/code prompts and improved accepted decode about `1.05-1.06x` across cache1024/3072/3584/4096 in the original cache sweep. A newer direct cache3584 width/pmin study keeps fixed nmax1 as the strongest width and shows `--spec-draft-p-min 0.5` exact with `+3.65%` decode and `-1.34%` process-read bytes versus pmin0 in the same run; do not use pmin0.8. Joint cache4096 is the strongest text-shape T4 diagnostic (`7.820871 -> 8.237277 accepted tok/s`, `1.053243x`). With normal GPU mmproj offload it is not vision-capable under the VRAM gate because a real mmproj vision probe reached `6294MiB` on the v13 binary; however a controlled v13 probe with `--no-mmproj-offload` answered the same simple red image at `5691MiB` VRAM while raising VmHWM to `1.843GB`. That makes cache4096 vision-capable only as a RAM-tight CPU-mmproj memory tradeoff, not as the default owner instruction. Joint cache3584 remains the lower-risk vision-capable diagnostic: exact output, `7.021248 -> 7.355108 accepted tok/s` (`1.047550x`), text VRAM `5183MiB`, vision-inclusive probe `5765MiB` (`379MiB` under6GiB), VmHWM text shape `1.342GB`; process read mean rises `1.094212x` while stream-read ratio is `1.024316x`. This is promising but not strong enough to replace the simpler noNextn/fallback owner baseline before RX570 measurement.

The same release already contains the integrated model parts `Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf.part01` through `.part13` and `manifest.json`. Integrated model sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`, bytes `19,200,874,912`; with mmproj total `19,815,069,440B` (`184,930,560B` under cap). Do not overwrite the noNextn file.

Download it into a separate directory with the integrated manifest; do not reuse or overwrite the noNextn directory:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-integrated-mtp-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest.json `
  -ManifestSha256 15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac
```

Expected model path: `E:\qwen4-boom-integrated-mtp-models\Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`.

If owner/ChatGPT chooses this second arm, use the same server settings as the primary candidate plus:

```powershell
$env:LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH='1'
# append these exact arguments to the windows_server_benchmark.py command;
# each flag/value must be a separate --extra-server-arg item:
#   --extra-server-arg=--spec-type --extra-server-arg=draft-mtp `
#   --extra-server-arg=--spec-draft-n-max --extra-server-arg=1 `
#   --extra-server-arg=--spec-draft-n-min --extra-server-arg=1 `
#   --extra-server-arg=--spec-draft-p-min --extra-server-arg=0.5
```

If and only if a later cache4096 **vision** diagnostic is attempted after cache1024/2048/3072/3584 headroom is proven, add `--extra-server-arg=--no-mmproj-offload` as a deliberate memory-tradeoff arm. In the controlled Linux/T4 v13 single-image probe this made cache4096 vision fit VRAM (`5691MiB`) but raised VmHWM to `1.843GB`; a repeated six-image diagnostic reached `2.574GB` RAM, so it cannot satisfy strict 2GiB even before long-context/concurrency. Do not use it in the first owner run and do not treat it as a safe default on the RX570 machine.

Keep `b2/ub2` and 800MB/s first. Do **not** assume MTP is a cache1024 speed win: the newest exact T4 owner-shape probe was slightly negative/neutral there (`0.988x` decode, `1.063x` process-read bytes vs nospec), and cache2048 was only neutral (`1.001x` decode, `1.057x` bytes); cache3072 was the first clearly positive direct point (`1.062x` decode, `1.088x` bytes). If owner/ChatGPT still runs the optional MTP arm at cache1024, treat it as an exactness/diagnostic control rather than an expected improvement. The performance-relevant MTP comparison starts only after cache1024 headroom is proven and cache2048 is checked; then step through cache3072/3584 if process VRAM remains comfortably below6GiB **with mmproj/vision included if vision will be used**; do not jump directly to cache4096 on the owner machine. Linux/T4 vision smoke with normal GPU mmproj offload and integrated MTP exceeded the cap at cache4096 (`6294MiB` max process VRAM on v13) but fit at cache3072 (`5252MiB`) and cache3584 (`5765MiB`). A controlled cache4096 `--no-mmproj-offload` single-image probe fit VRAM (`5691MiB`) and answered correctly, but VmHWM rose to `1.843GB` and a repeated six-image diagnostic reached `2.574GB` before long-context/vision concurrency, so use that only as a deliberate memory-tradeoff diagnostic, never as the first owner run. Wider nmax2 is impossible at ub2 because verification width exceeds the microbatch; in ub4 probes it was also weaker than fixed nmax1 and carried higher byte cost, so do not widen it. Higher-bit q3/asymmetric blk40 draft variants were also measured and are fail-closed: exact but slower (`6.20`/`5.89` vs `7.10` external-probe tok/s) with only `+1` accepted draft token across 192 final outputs, so the published q2nextn artifact remains the strongest MTP diagnostic. Count only final accepted completion tokens; rejected drafts are not output. If MTP is not faster on RX570 or read bytes rise too much, discard this arm and keep noNextn/fallback results unchanged.

## Concurrency diagnostic boundary

A warm Linux/T4 ten-request integrated-MTP diagnostic returned 10/10 correct numeric answers, but it is not strict evidence: the best parallel arm (`b4/ub4`) reached only `4.22` aggregate accepted tok/s for 320 final completion tokens, with `2.698GB` VmHWM and `5859MiB` process VRAM before long context or vision; `b8/ub8` was worse and a sequential control was faster (`4.83` aggregate tok/s). Keep owner A/B single-request `b2/ub2` unchanged. Do not present concurrency as passing the strict gate.

## Decision rule and hard boundaries

Report exact status, accepted output tokens/s end-to-end and server decode, RSS/private bytes, GPU dedicated bytes, process and physical disk bytes per request, startup seconds, content hashes, and server command. Candidate is useful only if generation is sane and speed/memory are not worse than fallback at matched settings. Corrected Linux/T4 evidence is diagnostically positive but not target proof: denseC accepted decode was 1.077605x the immutable owner fallback, end-to-end 1.087370x, process read/output 0.997926x, direct-I/O read wait 0.901311x, process VRAM -241MiB, with exact math/code token/content hashes in the two-prompt control; owner measurement still decides.

Do not interpret the diagnostic as release evidence:

- cloud/T4/Linux measurements are not RX570/Windows proof;
- q8_0 K / f16 V is a short owner diagnostic setting, not production-lossless quality evidence;
- no strict 100 tok/s, <=2GiB RAM, <=6GiB VRAM, long-context, production-shape concurrency, vision-quality or BF16-noninferiority claim exists; Linux/T4 simple red/blue vision smoke and a b16 10-request concurrency smoke passed. v13 includes the output-reserve fix intended to permit b2/parallel10 startup, but owner-shaped concurrency still requires explicit validation and these are not owner-target gates;
- production still stores full attention K/V rows; compress_ratio4 affects indexer scoring/selection rather than eliminating those rows. Lossless KV+indexer memory is about 2.89GiB at 128K for one request and far beyond cap at 1M or 10x concurrency, so no strict long-context claim exists; exact startup/owner measurements are still required.
