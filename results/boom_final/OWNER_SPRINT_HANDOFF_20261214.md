# Owner sprint handoff — Qwen4-Boom practical diagnostic, 2026-12-14

Status: **best practical diagnostic handoff, not strict RELEASE_GO**. Strict joint gates remain NOT_GO. Preserve the immutable fallback release `boom-final-20261212-c`, the published denseC release `boom-densec-joint-20261213`, and the immutable v13.1 Windows diagnostic release unchanged.

This revision adds the v13.3 runtime and bounded DFlash2 evidence. Cloud/T4 results are **not** RX570/Windows proof; they are mechanism and engineering evidence only.

## 1. What to use first

Primary practical candidate remains:

- model `Qwen4-Boom-denseC-splithead-noNextn.gguf`
- size `18,895,140,416` bytes
- sha256 `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`
- q8 mmproj `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete text+vision package `19,509,334,944` bytes
- release `boom-densec-joint-20261213`, manifest `manifest-nonextn.json` sha256 `d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb`

Do **not** replace it with TableFree for owner speed. TableFree passes package and bounded quality screens, but owner-shape memory-pressure traffic was decisively worse. denseC remains the quality-validated practical target.

## 2. Preferred runtime: verified v13.3 Windows diagnostic binary

Release: https://github.com/Yahor777/qwen4-boom/releases/tag/boom-v133-windows-ci-20261214

Runtime zip:

- asset `qwen4-boom-v133diag-windows-x64-vulkan-avx2.zip`
- sha256 `5a4f13d2cfa5755d1c33b5a3f31a7932dbeaf6b057befc0dc8fc12b26834364a`
- `llama-server.exe` sha256 inside the zip: `35cfff7d779417f42cffa4f9ed8c55262894f89e82ddbbd08e342d0d479fa08f`
- canonical input: llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + v13.3 rollup patch sha256 `8efaebbea02654846ef24e4f2e65d9922b66623901a7f79ed52adb55020347cc`
- CI provenance is attached to the same release
- the older v13.1 release remains available and untouched as a fallback, but it lacks the DFlash2 feature-tap and splithead fixes

PowerShell download/verify/extract:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-v133 | Out-Null
Invoke-WebRequest `
  -Uri https://github.com/Yahor777/qwen4-boom/releases/download/boom-v133-windows-ci-20261214/qwen4-boom-v133diag-windows-x64-vulkan-avx2.zip `
  -OutFile E:\qwen4-boom-v133\runtime.zip
$h=(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v133\runtime.zip).Hash.ToLowerInvariant()
if ($h -ne '5a4f13d2cfa5755d1c33b5a3f31a7932dbeaf6b057befc0dc8fc12b26834364a') { throw "runtime zip hash mismatch: $h" }
Expand-Archive -Force E:\qwen4-boom-v133\runtime.zip E:\qwen4-boom-v133\runtime
(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v133\runtime\llama-server.exe).Hash.ToLowerInvariant()
```

Expected last hash: `35cfff7d779417f42cffa4f9ed8c55262894f89e82ddbbd08e342d0d479fa08f`.

Static Polaris/RX570 audit: PASS-with-risks. No static correctness blocker was found; correctness uses Vulkan-1.0-core-class paths with graceful fallback. Performance risks are integer-dot absence on gfx803, partial fp16 compute, and unverified Windows AMD support for `VK_EXT_external_memory_host`. Watch stderr for host-memory-import fallback messages. This is still compile/hash/static evidence, not owner execution proof.

## 3. Download model and optional Sagittarius draft

denseC model package:

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the qwen4-boom checkout
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest-nonextn.json `
  -ManifestSha256 d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb
```

Optional Sagittarius-A DFlash2 draft, pinned external source:

```powershell
powershell -ExecutionPolicy Bypass -File .\download_dflash2.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models
```

Expected draft:

- file `Qwen4-35B-A3B-DFlash2-MXFP4.gguf`
- size `221,253,280` bytes
- sha256 `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`
- source `https://huggingface.co/Betelgeuse-AI/sagittarius-a`, revision `94f939c574afbe8c33aee717997969d8315371c0`, Apache-2.0

Draft tokens are proposals only. The target model verifies them; rejected draft tokens are never counted as output.

## 4. Environment for correctness-first runs

Set these in the same PowerShell before launching:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
```

These are correctness-first exact-batch controls. They can cost substantial speculative throughput. Bounded T4 evidence also matched greedy IDs without them, but that is not yet general numeric proof. First compare exact-control nospec and width4. Only after those outputs match should you optionally repeat with the three `GGML_VK_*` variables unset as a diagnostic upper bound.

Before every invocation: `Get-Process llama-server -ErrorAction SilentlyContinue` must be empty. Do not kill an unrelated owner process; stop only a stale benchmark child. `/health` does not identify which model is loaded.

## 5. Minimal owner A/B: denseC nospec vs DFlash2 width4

Use `-b 16 -ub 16` for both arms. Width2/ubatch2 can assert during DFlash2 draft initialization; batch width here is a server batching parameter, not an owner CPU-core cap.

Arm A, nospec control:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\sprint-v133-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v133\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\sprint-v133-ab\densec_nospec.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 16 --micro-batch 16 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v133-ab\densec_nospec.io.json `
  --request-timeout 420
```

Arm B, DFlash2 width4:

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v133\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --draft-model E:\qwen4-boom-nonextn-models\Qwen4-35B-A3B-DFlash2-MXFP4.gguf `
  --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-ngl all `
  --output E:\qwen4-boom-assistant\sprint-v133-ab\densec_dflash2_width4.json `
  --port 9972 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 16 --micro-batch 16 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v133-ab\densec_dflash2_width4.io.json `
  --request-timeout 420
```

Decision rule:

1. First compare `content_sha256` for the same task/repeat in both JSON files. They should match under greedy exact verification. If they do not, stop using speculative mode and preserve both logs.
2. Compare `server_predicted_tps_mean` and physical/process read bytes per output token. Width4 is useful only if speed improves without making owner-bandwidth traffic worse in practice.
3. Do not sum parallel requests and do not count `draft_n`; only accepted output tokens count. `draft_n_accepted` is diagnostic acceptance, not output by itself.

Cloud T4/Vulkan reference, not owner proof: denseC exact-control width4 was `7.90` vs `6.73` accepted decode tok/s nospec (+17.4%), exact greedy IDs 6/6, but process-read traffic worsened from about `90.8` to `110.6MB` per output token. Width7 was worse. Ponzles Q2_KX was neutral; Sagittarius remains the correct primary draft.

## 6. Vision smoke after text passes

Run vision without speculative draft first. DFlash2+vision is not validated.

```powershell
python .\runtime\boom_final\tools\windows_simple_vision_probe.py `
  --server-exe E:\qwen4-boom-v133\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --mmproj E:\qwen4-boom-nonextn-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf `
  --image .\results\boom_final\vision-test.png `
  --expect-substring blue `
  --output E:\qwen4-boom-assistant\sprint-v133-ab\densec_visionprobe.json `
  --port 9981 --threads 4 --affinity 0,1,2,3 --context 1024 `
  --max-tokens 64 --moe-cache-mib 3584 --moe-cache-cpu-share 0.0 `
  --batch 2 --micro-batch 2 --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 8000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v133-ab\densec_visionprobe.io.json `
  --request-timeout 300
```

Note: this vision command uses batch2 because it is nospec and memory-sensitive; do not treat its speed as directly comparable to the batch16 speculative A/B.

## 7. REAP66 experimental branch — important but not shippable yet

REAP66 artifact:

- release `boom-reap66-experimental-20261214`
- file `TableFree-REAP66-noNextn.gguf`
- size `5,737,056,448` bytes
- sha256 `661a855598b4135bd009ae67f482b12ae9105bea92efd048e02dd6170ef602e2`

Measured cloud owner-shape-like traffic:

- cold decode `4.151 tok/s`, process-read `1.514MB` per accepted token
- warm repeat decode `3.828 tok/s`, process-read `0.0MB` per accepted token
- this is the only artifact class so far that structurally eliminates steady-state expert streaming

Quality is currently unacceptable: prune-only PPL about `4.82` versus `2.52` unpruned/fallback and generation degenerates. The foreign anik adapter is only weakly aligned. A proof-of-fit oracle showed trained LoRA can reduce layer10 error, so recovery is not impossible, but deployable recovery is not yet proven.

DFlash2 on resident REAP66 is a strong future lever: bounded default-batching width4 gave 8/8 greedy exact IDs and about +32% warm speed with zero warm process-read bytes on T4, but the target is still quality-degenerate and numeric exactness is not broadly proven. Do not use REAP66 as the owner quality artifact yet.

## 8. Truthful gate matrix at this checkpoint

| gate | status |
|---|---|
| complete package <=20e9 B | PASS for denseC-noNextn package `19,509,334,944B` incl vision; adding Sagittarius diagnostic draft gives `19,730,588,224B` |
| >=100 accepted tok/s single request | FAIL/NOT CLOSE: best cloud owner-shape evidence remains single-digit tok/s for denseC; resident REAP66 diagnostics are tens of tok/s on T4 but quality-degenerate and not RX570 |
| model VRAM <=6GiB | short-context cloud process measurements around `5.4GiB` with draft are promising but not owner proof; long context/vision/concurrency not jointly proven |
| RAM <=2GiB attributable | short-context cloud process measurements around `1.7GiB` are promising but not strict physical/file-backed accounting; concurrency/context unresolved |
| SSD <=14MB/accepted output | FAIL for denseC: about `90.8-110.6MB` process-read per output token in latest T4 controls; PASS only for warm/cold REAP66-class traffic, whose quality fails |
| 2 physical CPU cores | owner harness uses logical `0,1,2,3` interpreted as two physical cores plus SMT |
| true 128K-1M context | NOT GO: memory arithmetic fails jointly; FWHT4 attention compression is validated research but not integrated and indexer validation remains incomplete |
| 10 independent concurrent requests | functional short probes only; performance/RAM far from strict gate |
| BF16-like quality | denseC/fallback usability-equivalent in bounded screens, but BF16 noninferiority not proven; REAP66 quality fails |
| vision | real mtmd smoke passed in cloud for denseC/TableFree family; owner RX570 validation pending |
| offline | PASS for local artifacts |

## 9. Research result that must not be confused with delivery

FWHT4 attention K/V compression passed production-tensor e2e perplexity-neutral screens and a Vulkan-1.0-core shader compiles. Indexer q8 is selection-safe at operator level, but joint long-context validation is structurally incomplete. FWHT is future context-memory work, not part of v13.3 and not a reason to claim 128K-1M.

Strict release remains **NOT_GO**. The correct owner experiment now is denseC v13.3 nospec vs width4 exact-output A/B, while recovery training for REAP66 continues.
