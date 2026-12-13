# Owner/ChatGPT denseC-noNextn diagnostic handoff — 2026-12-13

Status: **alternate VRAM/package-headroom diagnostic arm, not RELEASE_GO and not an owner-hardware result**. After the matched Linux/T4 cache3072 comparison, the immutable production fallback remains the best measured operational diagnostic because denseC was slightly slower; this noNextn artifact is still worth one matched owner A/B only if RX570 behavior differs or VRAM headroom matters. Preserve the immutable fallback release `boom-final-20261212-c` and `E:\Qwen4-Boom-Today.cmd` unchanged. Do not overwrite existing model/runtime files.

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

Runtime boundary: removing NextN is **not** a runtime speed or memory optimization in nospec mode, because the integrated artifact already skipped `blk.40` when MTP was disabled. The gain is package bytes and removing a speed-negative optional component. Quality position: same denseC trunk as the measured diagnostic; indistinguishable from production q3d6 within the measured downstream noise, but **not BF16-noninferiority proof**.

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

```powershell
cd E:\qwen4-boom-assistant\repo
powershell -ExecutionPolicy Bypass -File .\build.ps1 `
  -LlamaCppDir E:\qwen4-boom-llama.cpp-v10-worktree `
  -BuildDir E:\qwen4-boom-llama.cpp-build-v10 `
  -AdditionalPatchPath .\runtime\boom_final\patches\llama-pr65-io-vkalloc-expertpipe-qd2-splithead-vulkanexact-rollup-v10.patch `
  -ExpectedAdditionalPatchSha256 2c6f0610bc68e81c67653bee5538de1cd47ce540271b1290bb81dad4eac0362f `
  -AdditionalTreeManifestPath .\runtime\boom_final\patches\IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_VULKANEXACT_RUNTIME_TREE_MANIFEST_V10.json `
  -ExpectedAdditionalTreeManifestSha256 f1247312f324dbf30224bb844cdbd530b7b7abb9151ec1b11e8fac329094cc1d `
  -Clean
```

For exact-controls A/B, set these in the same PowerShell before benchmark commands:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
```

## Short guarded cache1024 A/B at 800 MB/s

Run candidate and fallback with identical settings. No MTP flag. No vision in this first test. Bounded: 3 prompts x 1 repeat x 64 tokens, timeout 420 seconds.

Candidate:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\nonextn-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v10\bin\Release\llama-server.exe `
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
  --server-exe E:\qwen4-boom-llama.cpp-build-v10\bin\Release\llama-server.exe `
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

## Decision rule and hard boundaries

Report exact status, accepted output tokens/s end-to-end and server decode, RSS/private bytes, GPU dedicated bytes, process and physical disk bytes per request, startup seconds, content hashes, and server command. Candidate is useful only if generation is sane and speed/memory are not worse than fallback at matched settings. Linux/T4 evidence is cautionary: denseC accepted decode was 0.963130x fallback, process read/output 1.037418x, process VRAM -241MiB, VmHWM +155,729,920B; do not expect a speedup before owner measurement.

Do not interpret the diagnostic as release evidence:

- cloud/T4/Linux measurements are not RX570/Windows proof;
- q8_0 K / f16 V is a short owner diagnostic setting, not production-lossless quality evidence;
- no strict 100 tok/s, <=2GiB RAM, <=6GiB VRAM, long-context, production-shape concurrency, vision-quality or BF16-noninferiority claim exists; Linux/T4 simple red/blue vision smoke and a b16 10-request concurrency smoke passed, but b2/parallel10 fails server startup in this runtime and these are not owner-target gates;
- production still stores full attention K/V rows; compress_ratio4 affects indexer scoring/selection rather than eliminating those rows. Lossless KV+indexer memory is about 2.89GiB at 128K for one request and far beyond cap at 1M or 10x concurrency, so no strict long-context claim exists; exact startup/owner measurements are still required.
