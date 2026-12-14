# SUPERSEDED — do not use as the primary owner handoff

This older denseC integrated handoff is retained only for provenance. It contains stale v10 patch references and a stale early hash-contaminated negative statement about integrated MTP. Use `OWNER_CHATGPT_NONEXTN_HANDOFF_20261213.md` instead: it has the corrected noNextn-first A/B, the v11 owner runtime patch, and the corrected optional integrated-MTP diagnostic instructions.

---

# Owner/ChatGPT denseC joint diagnostic handoff — 2026-12-13

Status: byte-verified experimental diagnostic, not RELEASE_GO and not an owner-hardware result. Preserve the existing fallback release `boom-final-20261212-c` and `E:\Qwen4-Boom-Today.cmd` unchanged. Do not overwrite existing model/runtime files.

## Exact artifact and provenance

Release: `boom-densec-joint-20261213`

Target GGUF: `Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`

- size: `19,200,874,912` bytes
- sha256: `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`
- mmproj: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete package: `19,815,069,440` bytes; headroom under 20e9: `184,930,560` bytes
- release manifest sha256: `15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac`

Integration commit for scripts/evidence: `8872a85cf8d1a6c1a5b88d018a3b65432bc44178` or later PR65 HEAD. Runtime source pin remains llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.

Runtime patches for the recommended exact-Vulkan diagnostic build:

- canonical patch sha256 `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`
- additive v10 patch `runtime/boom_final/patches/llama-pr65-io-vkalloc-expertpipe-qd2-splithead-vulkanexact-rollup-v10.patch`
- additive v10 patch sha256 `2c6f0610bc68e81c67653bee5538de1cd47ce540271b1290bb81dad4eac0362f`
- additive v10 tree manifest sha256 `f1247312f324dbf30224bb844cdbd530b7b7abb9151ec1b11e8fac329094cc1d`

v10 is rollup v9 plus exact Vulkan batch-invariance controls. It does not include resident-`blk40` or equal-ubatch MTP patches; those are unnecessary for the recommended nospec first A/B.

## What is already proven and what is not

Proven locally:

- denseC rewrite byte-exact: `18,941,933,048` bytes, sha256 `d94a057942c1efa99a4a4b5d47432b443911e2374bd55a392683aceb52134276`
- denseC+split-head+integrated artifact byte construction verification PASS: all 872 payloads compared byte-exactly
- denseC+split-head paired downstream diagnostic gate was quality-neutral (mean KLD delta `-0.00396` vs production), with boundaries recorded in PR65
- integrated MTP exact token equality passed in controlled CPU/Vulkan diagnostics

Negative/limits:

- Integrated MTP is **not speed-positive** in cache1024 streaming diagnostics: quick denseC artifact nmax1 `0.839x` speed/`1.147x` bytes; nmax2 `0.848x`/`1.138x`, despite exactness. Use nospec for first owner tests.
- External MTP full matrix independently agrees: fewer target scans are outweighed by multi-position expert-union bytes.
- Cloud T4/Vulkan/Linux is not RX570/Windows proof.
- DenseC primarily reduces package/dense weight bytes; it is not yet proven to solve streamed-expert SSD traffic.
- No strict 100 tok/s, RAM/VRAM/context/concurrency/vision quality claim.

## Download candidate without touching fallback

Use a separate directory:

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the checked-out qwen4-boom repo
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-densec-joint-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestSha256 15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac
```

Expected final file:

```text
E:\qwen4-boom-densec-joint-models\Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf
sha256 57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471
```

The script verifies every part and refuses non-matching overwrites.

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

For the exact-controls A/B, set these in the same PowerShell before benchmark commands:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
```

## Short guarded cache1024 A/B at 800 MB/s

Run candidate and fallback with identical settings. No MTP flag. No vision in this first test. Keep the run bounded: 3 prompts x 1 repeat x 64 tokens, request timeout 420 seconds.

Candidate:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\densec-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v10\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-densec-joint-models\Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf `
  --output E:\qwen4-boom-assistant\densec-ab\candidate_cache1024_800.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\densec-ab\candidate_cache1024_800.io.json `
  --request-timeout 420
```

Fallback control (same runtime, original immutable model; adjust path if your fallback lives elsewhere):

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v10\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\qwen4-boom-assistant\densec-ab\fallback_cache1024_800.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\densec-ab\fallback_cache1024_800.io.json `
  --request-timeout 420
```

Only after both cache1024/800 MB/s runs finish within guard limits, repeat the same pair with `-IoMaxBps`/argument `--io-max-bps 1400000000` and distinct output filenames. Do not run unbounded 1800-second jobs. Do not test cache2048 until cache1024 memory/headroom is proven.

## Decision rule for this A/B

Report these exact fields for each run: status, accepted output tokens/s end-to-end and server decode, process RSS/private bytes, GPU dedicated bytes, process and physical disk read/write bytes per request, startup seconds, content hashes, and server command. The candidate is useful only if quality-sensitive generation is sane and speed/memory are not worse than fallback at matched settings. MTP remains disabled regardless of this A/B until expert-traffic economics change.
