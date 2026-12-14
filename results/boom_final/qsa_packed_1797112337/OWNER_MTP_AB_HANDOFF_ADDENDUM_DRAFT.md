# Owner/ChatGPT/KaroX denseC integrated-MTP diagnostic A/B — handoff addendum DRAFT (static, hash-stamped)

Status: DRAFT addendum for coordinator integration, not yet an owner instruction. **This is an OPTIONAL LOW-PRIORITY diagnostic only, not a recommended owner candidate.** The decisive measurement: paired v13 cache4096 PACED 1.4GB/s 3-repeat probe shows integrated MTP outputs matched in that narrow probe but MTP was SLOWER (decode nospec 7.269291 vs nmax1 6.850500 tok/s, paired ratio mean 0.942354 sd 0.075655; end-to-end ratio 0.913548; bytes/accepted ratio 1.039317; raw hashes nospec f06b7d756d5915dd35091addaae752eaf8d9427409d2d36069b69e5e33fd7507, nmax1 87a0f21b15f5c4f11871631d3d27c0fe4df62550fac71032cba9e180bb1658e7). The earlier unpaced cache4096 positive is real but does NOT survive the owner-relevant bandwidth cap; at 800MB/s expect worse, not better. **Primary owner recommendation is denseC/noNextn nospec high-cache staging per the main handoff; run this arm only if the primary A/B completes early and research/diagnostic evidence is wanted.** Exactness caveat (quality-worker artifact DEC14_INTEGRATED_MTP_EXACTNESS_VALIDATION.json sha256 40295c2dc3fc23b8316bb50b855f22cf154490b3d9456a84859207994ab9e7f1): integrated MTP is 5/5 token/content exact under exact CPU kernel controls, but only 1/5 exact on Vulkan T4 even with the strongest documented VK+CPU controls. On Vulkan this arm is approximate/non-bit-exact speculative execution - it does NOT provide CPU-style exactness evidence. Preserve the immutable fallback release `boom-final-20261212-c` and `E:\Qwen4-Boom-Today.cmd` unchanged. Do not overwrite existing model/runtime files. Linux/T4 evidence is diagnostic only, not RX570 proof.

## Exact artifact

Release: `boom-densec-joint-20261213`

Model: `Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf` assembled from `.part01`..`.part13`

- model sha256: `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`
- model bytes: `19,200,874,912`
- mmproj: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, size `614,194,528`, sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- package total with mmproj: `19,815,069,440B` (`184,930,560B` under the 20e9 cap)
- manifest asset: `manifest.json`, sha256 `15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac`

Download into a SEPARATE directory (do not reuse/overwrite the noNextn directory):

```powershell
cd E:\qwen4-boom-assistant\repo
powershell -ExecutionPolicy Bypass -File .\download.ps1 `
  -WeightsRoot E:\qwen4-boom-integrated-mtp-models `
  -ReleaseTag boom-densec-joint-20261213 `
  -ManifestAssetName manifest.json `
  -ManifestSha256 15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac
```

Expected model path: `E:\qwen4-boom-integrated-mtp-models\Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf`. The script verifies every part and the assembled file; if it reports a missing asset, the release upload is incomplete — do not substitute another model.

## Runtime and environment

Same v13 build as the primary handoff (build instructions unchanged; do not rebuild if already built).

Set in the same PowerShell before benchmark commands (the benchmark script does NOT set these itself):

```powershell
$env:GGML_VK_BATCH_INVARIANT_MM='1'
$env:GGML_VK_FORCE_MUL_MAT_VEC_ID='1'
$env:GGML_VK_FA_FIXED_SPLIT_K='4'
$env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE='1'
$env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ='1'
$env:LLAMA_SERVER_SPEC_ADAPTIVE='0'
$env:LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH='1'
```

Exact-semantics notes verified against canonical source:

- `LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1` is REQUIRED for integrated draft-mtp nmax1 at b2/ub2: verification width 2 per sequence exactly fills microbatch 2, and the strict rollback inequality would otherwise reject the split. The relaxation is exactness-safe (whole trailing run still inside one ubatch). Without this env the server fails to run this shape. It is not needed for pure nospec runs.
- `LLAMA_SERVER_SPEC_ADAPTIVE='0'` is REQUIRED for fixed-width measurement; adaptive is ON by default and would silently vary width.
- `LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM` is NOT needed for this arm: it applies only to EXTERNAL sidecar draft models. Integrated blk40 MTP is inside the target model. Setting it is a harmless no-op here.
- The benchmark script itself sets `LLAMA_BOOM_STREAM_EXPERTS=1`, `LLAMA_BOOM_IO_FAIL_CLOSED=1`, `LLAMA_BOOM_IO_MAX_BPS`, `LLAMA_BOOM_IO_STAGE_BYTES`, `LLAMA_BOOM_IO_RATE_LEDGER` — do not set or override these manually.

## Stage 1 — cache1024 MTP vs nospec baseline (run first, both arms)

Bounded: 3 prompts x 1 repeat x 64 tokens, `--io-max-bps 800000000`, timeout 420s. Run MTP arm and the nospec control on the SAME integrated model back-to-back. Use DISTINCT ports per invocation (stale-server guard: before each run verify no llama-server.exe is still running, e.g. `Get-Process llama-server -ErrorAction SilentlyContinue` must be empty; a leftover server can silently serve the wrong measurement because /health does not identify the model).

MTP arm:

```powershell
New-Item -ItemType Directory -Force E:\qwen4-boom-assistant\mtp-ab | Out-Null
python .\runtime\boom_final\tools\windows_server_benchmark.py `
  --server-exe E:\qwen4-boom-llama.cpp-build-v13\bin\Release\llama-server.exe `
  --model E:\qwen4-boom-integrated-mtp-models\Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf `
  --output E:\qwen4-boom-assistant\mtp-ab\mtp_cache1024_800.json `
  --port 9973 --threads 4 --affinity 0,1,2,3 --context 512 `
  --max-tokens 64 --repeats 1 --gpu-layers 99 `
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.0 `
  --load-mode dio --stream-experts --batch 2 --micro-batch 2 `
  --cache-type-k q8_0 --cache-type-v f16 `
  --io-max-bps 800000000 --io-stage-bytes 8388608 `
  --io-rate-ledger E:\qwen4-boom-assistant\mtp-ab\mtp_cache1024_800.io.json `
  --request-timeout 420 `
  --extra-server-arg=--spec-type --extra-server-arg=draft-mtp `
  --extra-server-arg=--spec-draft-n-max --extra-server-arg=1 `
  --extra-server-arg=--spec-draft-n-min --extra-server-arg=1 `
  --extra-server-arg=--spec-draft-p-min --extra-server-arg=0.5 `
  --extra-server-arg=--spec-draft-ngl --extra-server-arg=all
```

`--spec-draft-ngl all` is included for exact provenance: all reference integrated-MTP probes pass it, and the canonical default is `auto` (-1), which is not proven identical to the measured shape. Do not omit it even though it is likely a no-op for integrated blk40 MTP at `--gpu-layers 99`.

nospec control (same model, same everything, NO spec args, port 9974): identical command minus the six `--extra-server-arg` pairs, `--output ...\nospec_cache1024_800.json`, `--io-rate-ledger ...\nospec_cache1024_800.io.json`, `--port 9974`.

Expectation framing: expect MTP to be NEUTRAL-TO-SLOWER at owner-relevant pacing at every cache size. Evidence summary: cache1024 one-repeat probes were sign-inconsistent noise; cache3584 repeated is noise/neutral (decode 1.000164, e2e 0.975995); cache4096 unpaced text-only repeated positive (decode 1.126798, e2e 1.097137) is REAL but does not survive pacing - the paired cache4096 paced 1.4GB/s 3-repeat probe is negative (decode ratio 0.942354, e2e 0.913548), and at 800MB/s it should be expected worse, not better, because MTP reads more bytes per accepted token at every cache size (ratio 1.039-1.044, all rows >1) while pacing caps the bandwidth those bytes can flow at. The value of this arm is diagnostic/research completeness, not speed and not Vulkan exactness evidence: although token/content hashes matched in the cited probes, the quality-worker validation shows Vulkan MTP is exact only 1/5 even under strongest controls (CPU controls: 5/5). Vulkan speculative acceptance is approximate/non-bit-exact in general. DO discard on guard violation or broken generation; on output mismatch see the exactness gate rule below - do not tune.

## Stage 2 — cache2048 (only after stage-1 memory/headroom is measured clean)

Same pair, `--moe-cache-mib 2048`, output filenames `*_cache2048_800.json`, ports 9975/9976. Gate: run only if cache1024 process VRAM measurement leaves clear headroom; projection rule: each MiB of cache adds exactly 1MiB device-resident capacity per model, apply per-model from the measured cache1024 value.

## Stage 3 — cache3584/4096 OPTIONAL diagnostics

Only if measured VRAM headroom permits AND the vision requirement is decided first:

- Evidence expectations per cache size: cache3584 MTP is noise/neutral on speed - run it only as a memory-scaling data point. cache4096 MTP unpaced positive does NOT generalize to paced operation: the decisive paired paced 1.4GB/s probe is negative (0.942354 decode), so even cache4096 is not an expected owner win. Any cache4096 run is diagnostic-only; the byte increase (process-read bytes per accepted token ratio ~1.039-1.044) must be reported, not just speed.
- Text-only cache3584/4096 may proceed if projected VRAM stays comfortably below 6GiB with margin for driver variance.
- Vision memory classification: stripping NextN does NOT make GPU-mmproj cache4096 vision fit - denseC-noNextn nospec cache4096 simple vision still measured 6298MiB, over cap. Integrated MTP with normal GPU mmproj offload likewise exceeded the cap at cache4096 (6294MiB) but fit cache3072 (5252MiB) and cache3584 (5765MiB). Do not attempt vision-inclusive cache4096 on the owner machine except as a deliberate memory-tradeoff experiment with `--extra-server-arg=--no-mmproj-offload`, which trades VRAM for RAM (VmHWM 1.843GB single-image, 2.574GB repeated six-image on T4 — violates strict 2GiB RAM). Never as first run.
- 1.4GB/s pacing note: the decisive T4 measurement was already taken at 1.4GB/s and is negative (0.942354 decode ratio). Repeating it on the owner machine is optional; if time is short, the 800MB/s pair alone suffices as the owner-relevant stricter point. Do not run unbounded jobs.

## Warmup semantics

The benchmark script does not pass `--no-warmup`, so the server default warmup (enabled) applies. This is justified for the A/B rather than a defect: both arms run identical warmup, generation throughput is measured per-request after startup, and startup-seconds comparisons against Linux/T4 probes are not meaningful on the owner machine anyway. If exact probe reproduction of the startup-seconds metric is ever required, add `--extra-server-arg=--no-warmup` to BOTH arms, never one.

## Hard rules

- nmax1 ONLY. nmax2 is impossible at ub2 (verification width exceeds microbatch) and was weaker at ub4. pmin 0.5 only; pmin 0.8 fail-closed, pmin0 is the reference not the candidate.
- Count only final accepted completion tokens; rejected drafts are not output.
- Exactness gate: record token/content hashes of both arms per prompt. A mismatch on Vulkan is EXPECTED POSSIBLE and is not a verification-logic failure: Vulkan MTP is exact only 1/5 under strongest controls (CPU controls exact 5/5), so a mismatch alone does not invalidate the run and must not be tuned away. Report match/mismatch per prompt as data. Stop and report (still without tuning) only if generation is broken/insane, outputs diverge structurally rather than in isolated token positions, or a mismatch appears in the nospec control itself.
- Stop conditions: guard trip, process VRAM materially above projection, broken generation, physical disk pacing above cap, or any leftover-server suspicion.

## What owner/ChatGPT/KaroX should report per run

From each benchmark JSON + ledger: accepted end-to-end tok/s and server decode tok/s, exact output token/content hash per prompt, RSS/private bytes peak, GPU dedicated bytes peak, process read bytes and physical disk bytes per output token, startup seconds, the exact command line, ports used, confirmation that no stale server was running, and whether the run completed within timeout. Plus the decision inputs: cache size, pacing, MTP vs nospec pairing, and per-prompt hash match/mismatch classification (Vulkan-approximate expected).
