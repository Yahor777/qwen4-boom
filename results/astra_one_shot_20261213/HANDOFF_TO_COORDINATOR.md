# Coordinator handoff · NO_RELEASE_GO

Branch devin/astra-one-shot-20261213 from PR65 at 539b057a05d744a68f875de39d92ad92e35ed1e2. The audit cutoff including PR65 d73c500, PR67 239037a and worker heads is in references.json. Integrate the measurement fixes independently of the experimental assets. Keep release boom-final-20261212-c as fallback.

## Runnable alternative

BEST_RUNNABLE_MANIFEST.json pins both download URLs and the build. Apache-2.0 per cards. Teacher ancestry is publisher-reported. Only VM-local verification. No private capture, model or Windows binary transfer. Model and projector are 15521959520 and 902822112 bytes, total 16424781632. No extra table. Native MTP tensors counted and unused. No extra adapter. The VM CUDA build files listed separately add 109591256 bytes if bundled together, excluding platform dependencies. REPRODUCE.md includes build, smoke and full rerun commands. SHA256SUMS covers the submitted evidence.

| Input | SHA-256 |
|---|---|
| TableFree Q3 | 840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6 |
| BF16 projector | fe319402da98329567669f17b6dc097055f31ead969c7f66b284faba17e0d71f |
| Curated patch on 59b716523f1ba73be12a9f0f51eb4c072b7fa523 | 783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71 |
| 49-entry source manifest | 61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9 |
| 930-record trace | 5da78d29dccd0f543787d4bb1e84a7b4689611680e1bef5eeacc3da9cb08c89e |

## Regression gates

The fallback header has 160003584 stored rows and the runtime copies 64001432 bytes of sorted IDs. 687515 packed rows cross a 4 KiB page boundary. Include the ID vector and measure page traffic directly. See ple.json for file offsets.

- Measurement tools must reject unavailable or invalid requested PDH, NaN, malformed SHA, incorrect CPU masks, counter resets and incomplete streams. Keep post-TTFT rate null. Compare exact server completion usage with token IDs. PASS_PROCESS_EXITED and benchmark PASS cover their own checks only.
- PR67 correction at d367a33 confirms the divisor error. Use 93 positions. At fixed totals the factor is 93/16 = 5.8125. Independent replay matches both small caps at 23,592,960 B/position and the 57 MiB cap at 1,747,175 B/position (440,898 hits, 35,262 misses). The previous 57 MB run had 636 fewer slots and 230 more misses. Even retaining every cold key costs 1,745,094 B/position for this trace and read layout. Check live writes, tail order and parity after ring eviction before reuse.
- Quality lane should bind the corrected residual module to each run, require nonzero initial gradient, hash complete ordered inputs and weights, reject unknown splits and verify position identity across layers and output captures. Normalize the auxiliary term consistently. Require true packed output and full downstream logits on held documents.
- Speed lane should bind every binary and loaded DLL, record physical cores and monitor VRAM plus unique file-backed RAM. Separate asynchronous submit and completion. The T4 joint run missed both memory limits and speed. Do not transplant the rejected dictionary or promote TableFree on package size alone.

## Guarded Windows diagnostic recipe

For an explicitly authorized coordinator lease only. No PC access was used here. The cloud joint run used ten 128K allocations and already needs over 27 GiB host context. Skip that allocation on the owner PC. The smaller diagnostic below is expected to stop at a resource threshold. Use only when the coordinator has independent file-cache, driver VRAM and whole-device observers with abort capability. The Python guard checks sampled RSS, process private memory, the Job Object and physical disk. Its limits cannot guarantee the full attribution contract.

Run from a checkout with LF line endings to preserve evidence digests. Use the repo root in PowerShell with Python 3.10+, psutil, Vulkan SDK and build tools. Set ASTRA_ROOT to a dedicated absolute scratch directory on the leased volume with the verified pair. Set ASTRA_DISK to the exact NM620 PhysicalDisk instance and ASTRA_CPUS to two comma-separated logical IDs selected from at most two confirmed physical cores including SMT siblings. Verify the adapter and loaded DLLs before accepting measurements.

~~~powershell
$ErrorActionPreference = 'Stop'
$w = $env:ASTRA_ROOT
if (!$w -or !$env:ASTRA_DISK -or !$env:ASTRA_CPUS) { throw 'Missing lease configuration' }
$d = 'results/astra_one_shot_20261213'
python "$d/verify.py" --weights $w
if ($LASTEXITCODE) { throw 'Evidence or GGUF mismatch' }
.\build.ps1 -LlamaCppDir "$w\llama-src" -BuildDir "$w\vk" -Jobs 2
$b = Get-Content "$w\vk\qwen4-boom-build-info.json" -Raw | ConvertFrom-Json
$m = Get-Content "$d/BEST_RUNNABLE_MANIFEST.json" -Raw | ConvertFrom-Json
if (!$b.tree_exact_match -or !$b.vulkan_requested -or $b.actual_sha -ne $m.runtime.revision -or $b.patch_sha256 -ne $m.runtime.patch_sha256 -or $b.tree_manifest_sha256 -ne $m.runtime.canonical_manifest_sha256 -or (Get-FileHash $b.llama_server).Hash -ne $b.llama_server_sha256) { throw 'Build mismatch' }
$server = $b.llama_server
python runtime/boom_final/tools/windows_resource_guard.py --output-dir "$w\guard" --label tf-smoke --estimated-rss-bytes 21474836480 --estimated-disk-write-bytes 10485760 --max-rss-bytes 2147483648 --max-private-bytes 2147483648 --use-windows-job --windows-job-memory-bytes 2147483648 --physical-disk-instance $env:ASTRA_DISK --max-physical-disk-bps 100000000 --affinity $env:ASTRA_CPUS --sample-ms 100 --wall-limit-s 120 -- $server -m "$w\wolle-one-checkpoint-Q3_K_XL.gguf" --mmproj "$w\mmproj-BF16.gguf" --offline --host 127.0.0.1 --port 19056 -t 2 -tb 2 -ngl 3 -c 1024 -np 1 --no-warmup
~~~

If the guard reaches readiness, use a second terminal during the lease for a bounded smoke request.

~~~powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:19056/completion -ContentType application/json -Body '{"prompt":"The capital of France is","n_predict":2,"temperature":0,"return_tokens":true}'
~~~

The preflight estimate accounts for possible unguarded demand. Keep the 2 GiB stops. Preserve the reason for any preflight block or guard stop. An independent controller must stop at 3221225472 B attributable VRAM or 2147483648 B total attributable RAM, including mapped files and caches counted once. Release requires the full Windows contract on one build including paired original teacher quality, vision, 128K through 1M, ten independent workloads and at least 100 final output tokens per second for one request with physical reads plus writes at most 100000000 B/s.
