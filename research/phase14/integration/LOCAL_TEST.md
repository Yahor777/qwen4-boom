# Phase14 Ready local test guide

## CPU-stable default (recommended first)

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
powershell -ExecutionPolicy Bypass -File .uild.ps1
powershell -ExecutionPolicy Bypass -File .\smoke.ps1 -SkipHashCheck
```

The first download verifies SHA256 during download. `-SkipHashCheck` only avoids re-hashing 21GB before smoke; omit it for full verification.

## Start the API server

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 -Parallel 10 -ContextPerSlot 2048 -Port 9940 -Threads 6 -Cpu
```

The server binds only `127.0.0.1`. Total KV pool is derived as `Parallel * ContextPerSlot` (20,480 tokens in this example), not one accidental 8K pool shared by all slots. Add `-ApiKey <key>` if desired. Speculative decoding is intentionally off by default because exactness failed; `-EnableSpec` is diagnostic only.

Example request:

```powershell
curl http://127.0.0.1:9940/v1/chat/completions `
  -H 'Content-Type: application/json' `
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Parallel benchmark

```powershell
powershell -ExecutionPolicy Bypass -File .ench_parallel.ps1 -ParallelLevels '1,2,4,8,10' -ContextPerSlot 2048 -Threads 6 -MaxTokens 24
```

Outputs: `PARALLEL_BENCH.csv`, `PARALLEL_REQUESTS.jsonl`, `PARALLEL_ISOLATION.json`, `MEMORY_TRACE.csv`, and per-server logs in the chosen output directory.

## Honest limitations

- Windows/RX570 execution is not yet measured in this session; the VM has no GPU/Vulkan device.
- The Ready profile uses external Unsloth/GUFO weights and exceeds the final 10GB target.
- Target-only CPU is the stable default. DFlash2/MTP speculative mode is not exactness-approved.
- Vision smoke is functionality only, not a quality benchmark.
