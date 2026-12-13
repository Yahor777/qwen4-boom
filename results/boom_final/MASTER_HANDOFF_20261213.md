# Qwen4-Boom master handoff 2026-12-13 checkpoint

Status: diagnostic short generation is real on owner RX570, but there is no GO. The measured result is 6 accepted output tokens at 2.03147 tok/s in a short single request, about 49.23x below the 100 tok/s gate. RAM/context/quality/concurrency remain unproven. Preserve the working owner runtime and model files; do not overwrite them.

## Actual measured anchor

Owner evidence `results/boom_final/OWNER_PACER_TARGET_EVIDENCE_V1.json` and copied PR comments under `results/boom_final/owner_target_handoff_20261213/`:

- cache1024 MiB, c512, b2, ub2, q8_0 K / f16 V, no vision, 800 MB/s paced reads
- raw completion: 6 tokens, `predicted_per_second=2.03147`, RSS 744,017,920 B, private commit 4,300,607,488 B, GPU delta 2,969,415,680 B, physical SSD peak 648,376,479 B/s
- chat completion: correct `Paris`, 2 completion tokens, wall 13.27 s, RSS 793,919,488 B, GPU delta 2,954,313,728 B, physical SSD peak 622,803,551 B/s
- boundary: short context, one request, partial telemetry; 5.5 GiB commit is not a 2 GiB physical-RAM proof; no joint acceptance claim

## Exact source provenance in this checkpoint

- integration branch: `devin/boom-final-integration-b65086`, PR65
- current integration checkpoint after this handoff update: `73ba2c2` plus this documentation commit; use `origin/devin/boom-final-integration-b65086` as instructed below because it carries the exact validated patch hashes
- pinned llama.cpp: `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
- canonical patch sha256: `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`
- canonical tree manifest sha256: `61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9`
- additive paced-read patch: `runtime/boom_final/patches/llama-pr65-paced-read-v3.patch`
- additive patch sha256: `700ae1b51a39298310a8097ceb251f9e0095d948bae92e9d07005a99a1560866`
- additive final tree manifest sha256: `cced9be683576bd283460acca6179bcc85289f7afc778b710a9b519bf40e0108`
- target model sha256: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`

Known v3 gap: the pacer covers `llama_file` buffered/direct Windows reads, including streamed expert reads that go through `llama_file`, and v3 adds a periodic/atexit aggregate `LLAMA_BOOM_IO_RATE_LEDGER` with read and llama_file write workload counters; Linux full CPU-only `llama-server`/`llama-cli` compile passes, and a Linux direct-I/O unit control emitted parseable JSON with exact 8192 read + 8192 write byte accounting (`results/boom_final/PACED_IO_VALIDATION_V3_LINUXCPU.json`). It still does not prove coverage of GGUF metadata parsing or mmap/page-fault traffic, and the ledger/pacer have not yet been validated in a Windows target run. Treat v3 as a reproducible diagnostic baseline, not final paced-I/O closure.

## Exact pinned Windows build for ChatGPT/KaroX

Run in PowerShell on the owner machine. Use fresh E: paths so the working owner runtime remains untouched.

```powershell
git clone https://github.com/Yahor777/qwen4-boom.git E:\qwen4-boom-pr65
cd E:\qwen4-boom-pr65
git fetch origin devin/boom-final-integration-b65086
git checkout origin/devin/boom-final-integration-b65086
powershell -ExecutionPolicy Bypass -File .\download.ps1 -VerifyOnly
powershell -ExecutionPolicy Bypass -File .\build.ps1 `
  -LlamaCppDir E:\qwen4-boom-llama.cpp-paced-v1 `
  -BuildDir E:\qwen4-boom-build-paced-v1 `
  -Clean -Jobs 4
```

Required build output: `E:\qwen4-boom-build-paced-v1\qwen4-boom-build-info.json` must contain the two patch hashes above and `additional_tree_exact_match=true`. `start.ps1` refuses unversioned binaries.

## Matched A/B commands, cache1024 first

Terminal 1, canonical paced build at the measured 800 MB/s rate:

```powershell
cd E:\qwen4-boom-pr65
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
  -BuildDir E:\qwen4-boom-build-paced-v1 `
  -WeightsRoot E:\qwen4-boom-models `
  -Port 9940 -NoVision -GpuLayers all `
  -MoeCacheMiB 1024 -MoeCacheCpuShare 0.0 `
  -ContextPerSlot 512 -Parallel 1 -Threads 4 `
  -Batch 2 -MicroBatch 2 `
  -CacheTypeK q8_0 -CacheTypeV f16 `
  -LoadMode dio -IoMaxBps 800000000 `
  -PhysicalDiskMaxBps 1400000000 -PhysicalDiskInstance '2 E:' `
  -GuardOutputDir E:\qwen4-boom-assistant\paced-v1-a800
```

Terminal 2 after the server starts loading (same fixed prompt for every A/B run):

```powershell
cd E:\qwen4-boom-pr65
python runtime\boom_final\tools\short_generation_probe.py `
  --base-url http://127.0.0.1:9940 `
  --output E:\qwen4-boom-assistant\paced-v1-a800\short_generation.json `
  --wait-health-seconds 1800 --max-tokens 6
```

Stop the server with Ctrl+C in terminal 1 only after the probe exits. Then compare the owner working fallback `E:\Qwen4-Boom-Today.cmd` using the same conceptual short request, without editing or overwriting it.

For the 1.4 GB/s comparison run, repeat terminal 1/2 with only these changes:

```powershell
-IoMaxBps 1400000000 -GuardOutputDir E:\qwen4-boom-assistant\paced-v1-b1400
```

and output `paced-v1-b1400\short_generation.json`.

Do not run the two servers concurrently. Do not use `-AllowUnguarded`. If `PhysicalDiskInstance '2 E:'` is wrong on the machine, first inspect the guard/PDH instances and pass the correct E: instance; do not disable fail-closed disk telemetry.

## Runtime/context validation integrated from worker lane

PR67 artifact set cherry-picked into PR65 at `73ba2c2`: synthetic Linux CPU correctness-only validation passed 10-slot independence (70/70 exact), deterministic repeat, and exact fail-closed context budget accounting (69,838,724 B tiny fixture). Decode-time partial rollback is architecturally unavailable in hybrid memory (`seq_rollback_max=0`); rollback-dependent speculative flows must not assume it. These are not target performance or production-quality results.

## Decision rules

1. cache1024 is the first reproducible diagnostic because it is the owner-measured working configuration.
2. cache2048/3077 are optional later memory-risk probes only after allocation ledger and successful cache1024 telemetry.
3. Keep only an optimization if it improves accepted output tok/s or memory at fixed quality evidence. Do not count rejected drafts.
4. The next code blocker is allocator/placement ledger plus complete aggregate I/O accounting, not another reader duplicate.
5. Success criteria remain unchanged: 100 accepted tok/s one request, <=2 GiB attributable physical RAM, <=6 GiB model-attributable VRAM, <=2 physical cores, <=1.4e9 B/s physical SSD combined, <=20e9 B package, 128Ki-1Mi context, 10 concurrent, BF16-comparable quality, offline.
