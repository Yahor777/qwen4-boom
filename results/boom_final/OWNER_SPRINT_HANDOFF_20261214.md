# Owner sprint handoff — Qwen4-Boom practical diagnostic, 2026-12-14

Status: **best practical diagnostic handoff, not strict RELEASE_GO**. Strict joint gates remain **NOT_GO**. Preserve the immutable fallback release `boom-final-20261212-c`, the published denseC release `boom-densec-joint-20261213`, and the immutable v13.1/v13.3 Windows diagnostic releases unchanged.

Cloud Linux/T4/Vulkan measurements in this handoff are mechanism and engineering evidence only. They are **not** RX570/Windows proof. Accepted output means final completion tokens only; rejected draft tokens never count.

## 1. Bottom line at this checkpoint

1. **Best quality-validated practical artifact remains denseC-splithead-noNextn nospec.** It is complete with vision below the 20GB decimal cap and is the safest artifact for the owner to run, but it is slow and streams too many bytes.
2. **Best measured single-stream speed mechanism is official reduced-vocab MTP width2 only on a fully resident pruned target.** On degenerate REAP66/T4 it was exact 8/8 and improved warm accepted decode from `27.79` to `37.70 tok/s` (+35.7%) with zero warm process reads. It is rejected for cache-incomplete REAP128 because it increases expert-union traffic and is not robustly speed-positive there.
3. **Foreign-selection REAP128 is coherent but not acceptable quality.** It is a major improvement over degenerate REAP66 and may be useful as a fallback research artifact, but multilingual/factual damage is real and traffic is still roughly `21-33MB`/accepted token warm depending control.
4. **Native TableFree REAP selection is decisively closed as a structural negative.** Expanded 16,384-token/layer capture did not improve stability: Spearman mean `0.662` vs `0.667` at 4.6k and top128 half-overlap `75.3%` vs `76%`. Expert importance is highly diffuse/context-dependent, so no high-confidence fixed top128/256 subset passed the split-half guard; rank-based REAP pruning is a structurally fragile compression axis for this model family.
5. **Strict release remains impossible in this sprint.** True128K memory, 10-way concurrency memory/compute, 100 tok/s, SSD traffic, and quality do not jointly pass. All tested compression axes are now closed: rank-based REAP pruning, 2-bit requantization, small recovery adapters, and cache-incomplete speculative drafting.

## 2. Primary practical model package

Use this first for any owner A/B:

- model `Qwen4-Boom-denseC-splithead-noNextn.gguf`
- size `18,895,140,416` bytes
- sha256 `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`
- q8 mmproj `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- complete text+vision package `19,509,334,944` bytes
- release `boom-densec-joint-20261213`, manifest `manifest-nonextn.json` sha256 `d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb`

Do **not** replace it with TableFree unpruned for owner speed. TableFree passes package and bounded quality screens, but owner-shape memory-pressure traffic is decisively worse.

## 3. Preferred runtime: verified v13.4 Windows diagnostic binary

Release: https://github.com/Yahor777/qwen4-boom/releases/tag/boom-v134-windows-ci-20261214

Runtime zip:

- asset `qwen4-boom-v134diag-windows-x64-vulkan-avx2.zip`
- zip sha256 `991411f2d1b7a004ebd6986e5f25f75cb9c6f61123d96e7497d3c61f48942e66`
- inner `llama-server.exe` sha256 `30728c5ddd7674b7d16a1ff9c933352f8e8bf5acb6f01e79cedd9e8ebf9d803a`
- canonical input: llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` + v13.4 rollup patch sha256 `f232f697561eab2f94d77c2c5983e7fc70e742335fee02a689ab053fc146ad37`
- runtime tree manifest sha256 `3c540ee6b781ebc0534b4b38fcfaadd75b42310abc3658bec1fcc430fe94b568`
- CI run `49280922182` succeeded; 17 binaries were byte-verified
- v13.4 default behavior is v13.3-compatible. Grouped batch-invariant matvec is opt-in with `GGML_VK_BATCH_INVARIANT_MM_GROUPED=1`.

PowerShell download/verify/extract:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-v134 | Out-Null
Invoke-WebRequest `
  -Uri https://github.com/Yahor777/qwen4-boom/releases/download/boom-v134-windows-ci-20261214/qwen4-boom-v134diag-windows-x64-vulkan-avx2.zip `
  -OutFile E:\qwen4-boom-v134\runtime.zip
$h=(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v134\runtime.zip).Hash.ToLowerInvariant()
if ($h -ne '991411f2d1b7a004ebd6986e5f25f75cb9c6f61123d96e7497d3c61f48942e66') { throw "runtime zip hash mismatch: $h" }
Expand-Archive -Force E:\qwen4-boom-v134\runtime.zip E:\qwen4-boom-v134\runtime
(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v134\runtime\llama-server.exe).Hash.ToLowerInvariant()
```

Expected last hash: `30728c5ddd7674b7d16a1ff9c933352f8e8bf5acb6f01e79cedd9e8ebf9d803a`.

For `start.ps1` provenance validation with the prebuilt zip, also download the additive build-info sidecar:

```powershell
Invoke-WebRequest `
  -Uri https://github.com/Yahor777/qwen4-boom/releases/download/boom-v134-windows-ci-20261214/QWEN4_BOOM_BUILD_INFO_V134_PREBUILT.json `
  -OutFile E:\qwen4-boom-v134\runtime\qwen4-boom-build-info.json
$h=(Get-FileHash -Algorithm SHA256 E:\qwen4-boom-v134\runtime\qwen4-boom-build-info.json).Hash.ToLowerInvariant()
if ($h -ne 'ccbffe31b9c71724c698b49cd971b42de8249bb1caf47d83671f227cbe30db11') { throw "build-info hash mismatch: $h" }
```

Static Polaris/RX570 audit: PASS-with-risks. No static correctness blocker was found; correctness uses Vulkan-1.0-core-class paths with graceful fallback. Performance risks are integer-dot absence on gfx803, partial fp16 compute, and unverified Windows AMD support for `VK_EXT_external_memory_host`. Watch stderr for host-memory-import fallback messages. This is compile/hash/static evidence, not owner execution proof.

## 4. Download model and optional drafts

denseC model package:

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the qwen4-boom checkout
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest-nonextn.json `
  -ManifestSha256 d3dda2d5736f5cbf95c4d77545362f147a781cb216c7efa12db781858d632ffb
```

After denseC has downloaded, the guarded interactive API server can be launched with the denseC-noNextn profile:

```powershell
cd E:\qwen4-boom-assistant\repo  # adjust to the qwen4-boom checkout
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
  -ProfilePath .\runtime\boom_final\ready_profile_densec_nonextn.json `
  -BuildDir E:\qwen4-boom-v134\runtime `
  -WeightsRoot E:\qwen4-boom-nonextn-models `
  -ExpertStreamPipeline -ExpertStreamParallelRead
```

This verifies the exact v13.4 binary/build-info and exact denseC/q8-mmproj hashes before starting. It serves the local OpenAI-compatible API with the guarded `--no-webui` default; use `-NoVision` only for text-only debugging. For a first low-memory run keep the default cache1024/context512 shape.

Optional Sagittarius-A DFlash2 draft, pinned external source:

```powershell
powershell -ExecutionPolicy Bypass -File .\download_dflash2.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models
```

Expected DFlash2 draft:

- file `Qwen4-35B-A3B-DFlash2-MXFP4.gguf`
- size `221,253,280` bytes
- sha256 `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`
- source `https://huggingface.co/Betelgeuse-AI/sagittarius-a`, revision `94f939c574afbe8c33aee717997969d8315371c0`, Apache-2.0

Optional official reduced-vocab MTP draft, experimental diagnostic:

```powershell
powershell -ExecutionPolicy Bypass -File .\download_mtp.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models
```

Expected MTP draft:

- file `qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf`
- size `510,283,552` bytes
- sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1`
- derived from `Qwen/Qwen4-35B-A3B` revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`Update MTP weights (1207)`), Apache-2.0
- corrected release manifest r2 `qwen4-mtp-width2-diagnostic-manifest-r2.json`, sha256 `796ca90f820b6685f2a561bbc85aad0d8583179be031d0ecc5a48bbea7fb7cd8` (r1 is superseded because it mislabeled decimal GB as GiB)

Draft tokens are proposals only. The target model verifies them; rejected draft tokens are never output.

## 5. Environment for correctness-first runs

Set these in the same PowerShell before launching:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
```

For the v13.4 grouped experimental path only, additionally set:

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM_GROUPED='1'
```

Do not enable grouped mode blindly for production use. It passed bounded exactness controls, including denseC RU, resident batch shapes, repeated-long-prompt and sampling smoke, but those are still bounded T4 diagnostics.

Before every invocation: `Get-Process llama-server -ErrorAction SilentlyContinue` must be empty. Do not kill an unrelated owner process; stop only a stale benchmark child. `/health` does not identify which model is loaded.

## 6. Minimal owner A/B: denseC nospec vs DFlash2 width4

Use `-b 16 -ub 16` for both arms. Width2/ubatch2 can assert during DFlash2 draft initialization; batch width here is a server batching parameter, not an owner CPU-core cap.

The commands below deliberately use `--moe-cache-mib 1024` as the safer first owner memory shape. The quoted cloud denseC `6.999tok/s`/`80.387MB` control was cache4096, so do not compare absolute cache1024 owner numbers against that cloud number; compare nospec vs width4 within the same owner run. If cache1024 completes with clear VRAM/RAM headroom, a second cache2048/cache4096 probe can be run explicitly.

Arm A, nospec control:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\sprint-v134-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v134\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --output E:\qwen4-boom-assistant\sprint-v134-ab\densec_nospec.json `
  --port 9971 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 16 --micro-batch 16 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v134-ab\densec_nospec.io.json `
  --request-timeout 420
```

Arm B, DFlash2 width4 diagnostic:

```powershell
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-v134\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --draft-model E:\qwen4-boom-nonextn-models\Qwen4-35B-A3B-DFlash2-MXFP4.gguf `
  --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-ngl all `
  --output E:\qwen4-boom-assistant\sprint-v134-ab\densec_dflash2_width4.json `
  --port 9972 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 16 --micro-batch 16 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v134-ab\densec_dflash2_width4.io.json `
  --request-timeout 420
```

After both arms finish, produce the exact-output/traffic comparison automatically:

```powershell
python .\runtime\boom_final\tools\compare_server_benchmark_ab.py `
  --a E:\qwen4-boom-assistant\sprint-v134-ab\densec_nospec.json `
  --b E:\qwen4-boom-assistant\sprint-v134-ab\densec_dflash2_width4.json `
  --out E:\qwen4-boom-assistant\sprint-v134-ab\compare_ab.json
```

Decision rule:

1. Require `exact_content_all_matched=true` in `compare_ab.json`. If false, stop using speculative mode and preserve both benchmark JSON files plus `.server.log` files.
2. Use the comparator `decode_after_ttft_tps` and physical/process read bytes-per-output ratios. Width4 is useful only if speed improves without making owner-bandwidth traffic worse in practice; `server_predicted_tps` is also reported as a secondary check.
3. Do not sum parallel requests and do not count `draft_n`; only accepted output tokens count. `draft_n_accepted` is diagnostic acceptance, not output by itself.

Cloud T4/Vulkan reference, not owner proof: denseC exact-control width4 was `7.90` vs `6.73` accepted decode tok/s nospec (+17.4%), exact greedy IDs 6/6, but process-read traffic worsened from about `90.8` to `110.6MB` per output token. Width7 was worse. RU is neutral/negative even with adaptive width. Ponzles Q2_KX, BF16 Radix, and OceanZ are closed.

## 7. REAP66/REAP128 experimental branch

### REAP66

Artifact:

- release `boom-reap66-experimental-20261214`
- file `TableFree-REAP66-noNextn.gguf`
- size `5,737,056,448` bytes
- sha256 `661a855598b4135bd009ae67f482b12ae9105bea92efd048e02dd6170ef602e2`

Measured owner-shape-like traffic:

- cold decode `4.151 tok/s`, process-read `1.514MB` per accepted token
- warm repeat decode `3.828 tok/s`, process-read `0.0MB` per accepted token
- this is the only artifact class so far that structurally eliminates steady-state expert streaming

Quality is unacceptable: prune-only PPL about `4.82` versus `2.52` unpruned/fallback and generation degenerates. The best fitted rank-8 adapter improves PPL only to `4.3646` at end-to-end scale `0.25`; generation still loops. It is not shippable.

### Foreign-selection REAP128

Artifact:

- file `TableFree-REAP128-noNextn.gguf`
- size `8,801,749,184` bytes
- sha256 `17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19`
- surgery validation PASS; 128 experts/layer
- release manifest `manifest-reap128.json`, sha256 `23d6770cc72d0b25f709b3e2e1f1d343ee17d54da78ef536f4f039cbc9cc4a09`

Quality/traffic boundary:

- PPL `3.7598` vs REAP66 `4.8213` and unpruned `2.5151`
- generation structurally coherent: math/code/json correct in bounded tests
- not acceptable quality: English factual hallucination, Polish answered in Spanish/Catalan, Russian failed «Войну и мир»; bounded vision smoke 4/5 literal, with digit7 answered as semantically correct `Seven`
- memory-pressure traffic: cold `79.6MB`/accepted, warm `33.3` then `22.6MB`/accepted and still falling; above the strict `14MB` budget
- warm decode in that control improved to `13.76 tok/s`, much better than REAP66 warm `3.828 tok/s`, but traffic fails

Foreign REAP128 is therefore a fallback research artifact, not the final best-quality candidate. Foreign-vs-native top128 overlap is only about 75%, but the expanded native experiment shows this is not simply fixable base mismatch: both selections are noisy samples of a diffuse expert-importance distribution.

Measured foreign-REAP128 MTP width2 integration is negative: exact 8/8, but warm repeat `13.52` vs `14.33` accepted tok/s nospec (-5.6%) and traffic worsened to `30.60` vs `24.71MB`/accepted warm (`33.92` vs `29.15MB` first-pass). This closes speculative drafting for cache-incomplete REAP128 in this sprint; probe sha256 `979494ec70ecd0e5f1d5ebdc1e8ce5e3c56b92ae3ae567fcea2a6b77353c0218`.

Experimental text-only REAP128 download/run, only after understanding the quality warning above:

```powershell
powershell -ExecutionPolicy Bypass -File .\download_reap128.ps1 `
  -WeightsRoot E:\qwen4-boom-nonextn-models

$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
$env:LLAMA_BOOM_STREAM_EXPERTS='1'
$env:LLAMA_BOOM_IO_FAIL_CLOSED='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
E:\qwen4-boom-v134\runtime\llama-server.exe `
  -m E:\qwen4-boom-nonextn-models\TableFree-REAP128-noNextn.gguf `
  -c 4096 -ngl 99 -cmoe --moe-cache-mib 3328 --load-mode dio `
  -b 2 -ub 2 -t 4 --host 127.0.0.1 --port 8091 `
  --cont-batching --jinja --reasoning off --fit off --no-webui
```

This exact REAP128 run is nospec. Do not attach MTP or DFlash2 drafts. The q8 mmproj is not validated with REAP128 in this sprint; the 4/5 vision smoke used a BF16 mmproj on the quality worker, so vision is not part of the owner-executable package here.


### Official MTP width2 on resident REAP66

Measured grouped exact resident diagnostic:

- exact greedy IDs `8/8`
- warm mean `37.70` vs `27.79` accepted decode tok/s nospec (+35.7%)
- math `36.79`, code `39.54`, RU `35.50`, EN `38.98`
- warm process reads exactly `0`
- process VRAM peak `5509MiB`, VmHWM `1,864,704,000B` (`1.737GiB`)
- probe sha256 `67ee2a6dc07b18db2ee6312673b9f5dcf51a0738a4fa9207329072f7f6a8b6d4`

This is the best measured single-stream speculative diagnostic. It is blocked by target quality, not by draft mechanics. It is not a concurrency solution: width1 remained mechanically correct under 10-way batching, but verification made the compute-bound batch slower and memory failed.

## 8. Vision smoke after text passes

Run vision without speculative draft first. Speculative+vision is not validated.

```powershell
python .\runtime\boom_final\tools\windows_simple_vision_probe.py `
  --server-exe E:\qwen4-boom-v134\runtime\llama-server.exe `
  --model E:\qwen4-boom-nonextn-models\Qwen4-Boom-denseC-splithead-noNextn.gguf `
  --mmproj E:\qwen4-boom-nonextn-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf `
  --image .\results\boom_final\vision-test.png `
  --expect-substring blue `
  --output E:\qwen4-boom-assistant\sprint-v134-ab\densec_visionprobe.json `
  --port 9981 --threads 4 --affinity 0,1,2,3 --context 1024 `
  --max-tokens 64 --moe-cache-mib 3584 --moe-cache-cpu-share 0.0 `
  --batch 2 --micro-batch 2 --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\sprint-v134-ab\densec_visionprobe.io.json `
  --request-timeout 300
```

## 9. Truthful gate matrix at this checkpoint

| gate | status |
|---|---|
| complete package <=20e9 B | PASS for denseC-noNextn package `19,509,334,944B` incl vision; REAP66/REAP128 are far below cap |
| >=100 accepted tok/s single request | FAIL/NOT CLOSE: denseC owner-shape remains single-digit; best degenerate-target T4 diagnostic is `37.70 tok/s`, not RX570 and not quality-valid |
| model VRAM <=6GiB | short-context compact resident controls around `5.5GiB` are promising; actual ctx131072 compact REAP66 measured `8183MiB` nospec and `8903MiB` MTP width2, so strict long-context FAIL |
| RAM <=2GiB attributable | single-stream width2 diagnostic VmHWM `1.737GiB` is close/promising. Ten-way ctx2048 memory is workload-history dependent: dedicated composition probe `2.105GB` decimal nospec (`1.960GiB`) / `2.573GB` decimal MTP width2 (`2.397GiB`); prior realistic harnesses reached `3.443-3.96GB` decimal. FAIL for MTP/realistic workload histories |
| SSD <=14MB/accepted output | FAIL denseC `80-110MB`; FAIL foreign REAP128 nospec warm roughly `21-33MB` depending control; cache-incomplete MTP width2 rows `17.49-40.89MB` (mean `30.60MB`); PASS only warm REAP66-class traffic, whose quality fails |
| 2 physical CPU cores | owner harness uses logical `0,1,2,3` interpreted as two physical cores plus SMT |
| true 128K-1M context | NOT GO: memory arithmetic and measured actual128K VRAM fail; 1M is further out of reach |
| 10 independent concurrent requests | functional exactness can be preserved, but memory fails and speculation is speed-negative in compute-bound continuous batching |
| BF16-like quality | denseC/fallback usability-equivalent in bounded screens but BF16 noninferiority not proven; REAP66 fails; foreign REAP128 is coherent but multilingual/factual-damaged |
| vision | real mtmd smoke passed in cloud for denseC/TableFree family; owner RX570 validation pending |
| offline | PASS for local artifacts |


### Long-context KV arithmetic independent of implementation

Qwen4 has 10 full-attention layers in 40 text blocks (`full_attention_interval=4`), with `num_key_value_heads=2` and `head_dim=256`. For one token in one full-attention layer there are `2*256=512` K values and 512 V values. Approximate cache bytes per token across all 10 full layers:

| cache format | bytes/token, 10 full layers | ctx131072 KV | ctx1048576 KV |
|---|---:|---:|---:|
| q8_0 K + f16 V, current measured shape | ~15,680 | ~1,960MiB | ~15.31GiB |
| q8_0 K + q8_0 V | ~10,880 | ~1,360MiB | ~10.63GiB |
| idealized 4-bit K+V without overhead | ~5,120 | ~640MiB | ~5.00GiB |
| estimated 4-bit K+V with scale metadata | ~5,760 | ~720MiB | ~5.63GiB |

This arithmetic is not a promise that 4-bit/FWHT preserves BF16-like quality. It establishes two constraints: (1) even ideal 4-bit exact-per-token KV for 1M is about5GiB before nonexpert weights, routed expert weights, linear-attention state, indexer state, compute buffers and fragmentation, so the simultaneous <=6GiB VRAM plus <=2GiB RAM gates leave no realistic room for a BF16-like quality-preserving resident implementation — moving KV from VRAM to host RAM does not create memory, it only moves the same attributable bytes; and (2) at128K, 4-bit class compression is necessary but not sufficient because the measured compact REAP66 process already uses `8183MiB` VRAM nospec before concurrency.

## 10. Research result that must not be confused with delivery

FWHT4 attention K/V compression passed production-tensor e2e validation at ctx4096: base PPL `7.2297`, fwht4 `7.2363` (+0.09%), joint fwht4+indexer-q8 `7.3187`. FWHT4 compounding-neutral is confirmed at tested scale. Indexer q8 is informative but not neutral, with roughly 1% class cost in the longest chunk. This is future context-memory work, not integrated into v13.4 and not a reason to claim 128K-1M.

## 11. Immediate decision tree

- Native REAP128 is closed: expert-importance instability is data-scale-invariant, so do not build or test a native artifact.
- Keep denseC-noNextn nospec as the owner-usable artifact and preserve foreign REAP128/REAP66+MTP only as experimental diagnostics.
- Adapter-transfer is closed mechanically negative (66-expert adapter shapes cannot load/transfer to the 128-expert artifact). Foreign REAP128 vision looks mostly intact in a tiny bounded smoke, with the only literal mismatch being semantically correct `Seven` for `7`.
- Q2_K requantization is closed as strictly dominated: `7,275,770,048B`, PPL `5.2795` vs REAP128-Q3 `3.7598` and REAP66-Q3 `4.8213`; it is worse than REAP66 quality at larger size. This was a pessimistic Q3→Q2 requant lower bound, not native Q2, but even ideal native Q2 cannot plausibly close the gap for quality-first use.
- Do not reopen width3+ MTP, width7 DFlash2, BF16 draft, OceanZ, ponzles, or DFlash2 concurrency. They are measured closed for this sprint.

Strict release remains **NOT_GO**. The correct owner experiment now is denseC v13.4 nospec vs width4 exact-output A/B; native REAP128 selection is closed negative, so there is no remaining pruning shortcut to wait for.
