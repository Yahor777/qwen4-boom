# Owner sprint handoff — Qwen4-Boom practical diagnostic, 2026-12-14

Status: **best practical diagnostic handoff, not strict RELEASE_GO**. Strict joint gates remain NOT_GO. Preserve the immutable fallback release `boom-final-20261212-c`, the published denseC release `boom-densec-joint-20261213`, and all existing owner files unchanged.

Pinned script/evidence commit for the commands below: PR65 commit `81d22e3d92b109f4ecb24aa0a010cb7ea39d0258` or later. The PowerShell scripts were parse-checked with real PowerShell 7.4.6: `build.ps1`, `start.ps1`, and `download_tablefree.ps1` all PARSE_PASS.

## 1. What to use first

Primary practical candidate remains:

- model `Qwen4-Boom-denseC-splithead-noNextn.gguf`
- size `18,895,140,416` bytes
- sha256 `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`
- q8 mmproj `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete package `19,509,334,944` bytes
- release `boom-densec-joint-20261213`, manifest `manifest-nonextn.json` sha256 `d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb`

Do **not** replace it with TableFree for owner speed. TableFree passes package size and quality screens, but owner-shape cloud memory-pressure measurement was decisively worse: `0.437-0.443 tok/s` and `2526-2680MB` process-read per accepted token versus a machine-controlled fallback at `0.893 tok/s` and `1244MB/token`. TableFree remains research-only until REAP66 measurements finish.

## 2. Verified Windows runtime binary — preferred path

Release: https://github.com/Yahor777/qwen4-boom/releases/tag/boom-v131-windows-ci-20261214

Runtime zip:

- asset `qwen4-boom-v13-windows-x64-vulkan-avx2.zip`
- sha256 `2666f4f9ff3f011abbf300288ca7793098ae716d920f8fc93a94887116a60916`
- canonical input: llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + canonical patch `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71` + v13.1-msvcfix patch `4d100112a991fe241a36df7cc2c4a36124dea939c782b22b6af9e760cecfe529`
- `llama-server.exe` sha256 inside verified zip: `c4c870d16d7b21fdb7cf7b14be091b224a7d81a516626da859059a2f1d87fb08`
- provenance/verification assets are attached to the same release

PowerShell download/verify/extract example:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-v131 | Out-Null
Invoke-WebRequest `
  -Uri https://github.com/Yahor777/qwen4-boom/releases/download/boom-v131-windows-ci-20261214/qwen4-boom-v13-windows-x64-vulkan-avx2.zip `
  -OutFile E:\qwen4-boom-v131\runtime.zip
$h=(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v131\runtime.zip).Hash.ToLowerInvariant()
if ($h -ne '2666f4f9ff3f011abbf300288ca7793098ae716d920f8fc93a94887116a60916') { throw "runtime zip hash mismatch: $h" }
Expand-Archive -Force E:\qwen4-boom-v131\runtime.zip E:\qwen4-boom-v131\runtime
(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v131\runtime\llama-server.exe).Hash.ToLowerInvariant()
```

Expected last hash: `c4c870d16d7b21fdb7cf7b14be091b224a7d81a516626da859059a2f1d87fb08`.

If the driver cannot load Vulkan execution, use the source build fallback: current `build.ps1` defaults are already v13.1-msvcfix and hash-pinned. Do not use the older v13 patch for a fresh Windows build; it is preserved for provenance but misses the MSVC `<chrono>` include.

## 3. Download denseC-noNextn without touching fallback

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the qwen4-boom checkout
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest-nonextn.json `
  -ManifestSha256 d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb
```

Expected exact model hash:

```text
2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed
```

## 4. Environment for every benchmark invocation

Set in the same PowerShell before launching:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
```

Before every invocation: `Get-Process llama-server -ErrorAction SilentlyContinue` must be empty. Do not kill an unrelated owner process; stop only a stale benchmark child. `/health` does not identify which model is loaded.

## 5. First bounded owner A/B — cache1024, 800MB/s, no vision

Candidate:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\sprint-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v131\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\sprint-ab\candidate_cache1024_800.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-ab\candidate_cache1024_800.io.json `
  --request-timeout 420
```

Fallback control, only if the immutable fallback file is already present:

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v131\runtime\llama-server.exe `
  --model E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf `
  --output E:\qwen4-boom-assistant\sprint-ab\fallback_cache1024_800.json `
  --port 9972 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-ab\fallback_cache1024_800.io.json `
  --request-timeout 420
```

Decision rule: candidate is useful only if generation is sane and accepted speed/memory/traffic are not worse than fallback at matched settings. If cache1024 has clear memory headroom, repeat the same pair at `--moe-cache-mib 2048` on fresh ports before trying cache3584/4096.

## 6. Vision smoke after text passes

Only after cache3584 text memory is proven, run the real image probe. Do not use `windows_server_benchmark.py` as vision evidence because it sends text-only prompts.

```powershell
python .\runtime\boom_final\tools\windows_simple_vision_probe.py `
  --server-exe E:\qwen4-boom-v131\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --mmproj E:\qwen4-boom-nonextn-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf `
  --image .\results\boom_final\vision-test.png `
  --expect-substring blue `
  --output E:\qwen4-boom-assistant\sprint-ab\candidate_cache3584_visionprobe_800.json `
  --port 9981 --threads 4 --affinity 0,1,2,3 --context 1024 `
  --max-tokens 64 --moe-cache-mib 3584 --moe-cache-cpu-share 0.0 `
  --batch 2 --micro-batch 2 --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-ab\candidate_cache3584_visionprobe_800.io.json `
  --request-timeout 300
```

## 7. Truthful gate matrix at this checkpoint

| gate | status |
|---|---|
| complete package <=20e9 B | PASS for denseC-noNextn package `19,509,334,944B` incl vision |
| >=100 accepted tok/s single request | FAIL/NOT CLOSE: best measured owner-shape evidence is single-digit tok/s, not 100 |
| model VRAM <=6GiB | plausible/short-cache measured in cloud, owner verification still required; vision cache4096 is over budget |
| RAM <=2GiB attributable | not proven under strict accounting; concurrency already exceeds |
| SSD <=14MB/accepted output | FAIL: denseC best controlled measurement about `80.387MB/accepted`; TableFree memory-pressure measurement far worse |
| 2 physical CPU cores | owner harness uses logical `0,1,2,3` interpreted as two physical cores plus SMT |
| true 128K-1M context | NOT GO: memory arithmetic fails jointly; FWHT research reduces 128K KV but does not solve 1M/x10 or expert traffic |
| 10 independent concurrent requests | functional short probe only; performance/RAM far from strict gate |
| BF16-like quality | usability-equivalent to production fallback in bounded screens, but BF16 noninferiority not proven |
| vision | real mtmd smoke passed in cloud; owner RX570 validation pending |
| offline | PASS for local artifacts |

## 8. Current research branch — do not run yet unless a later handoff says so

A TableFree-REAP66 experiment is in progress because it can theoretically cache all 2640 pruned experts in about `3.018GiB` and reduce warm steady-state expert SSD traffic toward zero. It is not currently an owner instruction: surgery output, quality, adapter transfer, cold/warm traffic, and memory are still unvalidated. Do not substitute TableFree or any pruned artifact for denseC-noNextn yet.
