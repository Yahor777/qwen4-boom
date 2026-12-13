# Qwen4-Boom master handoff 2026-12-13 checkpoint

Status: diagnostic short generation is real on owner RX570, but there is no GO. The measured result is 6 accepted output tokens at 2.03147 tok/s in a short single request, about 49.23x below the 100 tok/s gate. RAM/context/quality/concurrency remain unproven. Preserve the working owner runtime and model files; do not overwrite them.

Candidate selection matrix: `results/boom_final/CANDIDATE_SELECTION_20261213.json` sha256 `eb4c7aeb4858df42238f132cc384f2830a000737b1f4764826e834f8015e229d`. It selects the production q3d6 model plus exact v9 runtime as the best usable diagnostic, selects no strict release candidate, and records component statuses without blind stacking. It also marks integrated MTP plus split-head as a promising but unmeasured reconstruction lane because prior CPU speed neutrality does not rule out a disk-bound RX570 benefit. New analytic extension `results/boom_final/MTP_SPLITHEAD_JOINT_TRAFFIC_MODEL.json` sha256 `b3330d94dee609b5316c8132691e9af901cb76f47bcf4bb6d053b277028eeb32` estimates joint nmax2 at about `1.3535GB` logical active weight bytes per accepted output (`-38.75%` versus no-MTP normal), but this is not speed, SSD, quality, or RX570 proof. Runtime audit `results/boom_final/qsa_packed_1797112337/MTP_V9_RUNTIME_COMPAT_AUDIT.json` sha256 `b2d88b2dc8f6dfff84055be2c148ab896c9bbfb4564e23eafc010e4177e22ace` is positive: exact v9 already subsumes upstream MTP semantic fixes, MTP draft output is split-head-aware, and nextn expert traffic uses the same central cache/pacer/ledger, so zero graph-runtime patch surface is needed. The hard blocker is a verified nextn-containing GGUF; naive cache sensitivity still leaves roughly `18-41MB/token`, above the `14MB/token` strict SSD budget, so MTP is not a strict solution by itself. Separately, rediscovered sidecar evidence reopens a different speculative lane: `mtp_sidecar_probe.json` sha256 `eb9cb210b0e0dbf4c21797b1378be44d500355b7023fb5d8c5bd00d02c265642` measured q2K sidecar draft exact-overlap output and `+25.4%` CPU hot-cache speed at `87.5%` acceptance; `mtp_reduced_vocab_probe.json` sha256 `9c16c13e00c5a98271d358d9471e77a1142a05ecb8dfdf5b3cdcec2f60312d97` measured full-vocab q2K/outIQ1 draft `589,074,336B` with `91.0%` code acceptance. Reduced32k was faster on code but Russian-fragile and is not default. Package arithmetic for measured q3_K/denseq4/PLE-q1 target plus full-vocab sidecar plus vision is about `19,761,591,168B`, formally under 20e9, but target quality is weaker than selected q3d6 hybrid and deleted artifacts/runtime IO accounting/v9-Vulkan-owner measurements are unproven. This sidecar lane is now high-priority diagnostic evidence, not a selected candidate. Runtime audit `results/boom_final/qsa_packed_1797112337/MTP_SIDECAR_V9_RUNTIME_COMPAT_AUDIT.json` sha256 `344e9c6199c7bac62fd6ebc6658caf821a384c9bb20a8fceb874431e26a4d426` confirms zero runtime patch surface, but strict SSD accounting requires direct-io/full-read draft load because mmap lazy page-in bypasses the ledger; the draft cannot use streamed expert cache and must be resident. With current owner `ub2`, depth is capped at 1, giving an ideal IO-bound forward-shaped ceiling around `1.875-1.91x` at `87.5-91%` acceptance before overhead; this is not an RX570 measurement. The 589-959MB sidecar residency is a dominant strict RAM2 risk. Separately, q6_K row-parallel exact-kernel diagnostic `results/boom_final/q6k_rowparallel_kernel/q6k_rowparallel_summary.json` sha256 `6882ac0a98d3416de5510a2907087eb8384e2d9f340674b3338df800177b75e8` passes a narrow T4 kernel hypothesis (`22.912 -> 16.096us`, stdout exact 4/4) but remains diagnostic-only because end-to-end hostcache wall is neutral/noisy and expert I/O dominates.

## Actual measured anchor

Owner evidence `results/boom_final/OWNER_PACER_TARGET_EVIDENCE_V1.json` and copied PR comments under `results/boom_final/owner_target_handoff_20261213/`:

- cache1024 MiB, c512, b2, ub2, q8_0 K / f16 V, no vision, 800 MB/s paced reads
- raw completion: 6 tokens, `predicted_per_second=2.03147`, RSS 744,017,920 B, private commit 4,300,607,488 B, GPU delta 2,969,415,680 B, physical SSD peak 648,376,479 B/s
- chat completion: correct `Paris`, 2 completion tokens, wall 13.27 s, RSS 793,919,488 B, GPU delta 2,954,313,728 B, physical SSD peak 622,803,551 B/s
- boundary: short context, one request, partial telemetry; 5.5 GiB commit is not a 2 GiB physical-RAM proof; no joint acceptance claim

## Existing real generation and vision smoke evidence

Owner/RX570 production-model smoke already exists, but only for the older high-RSS mmap diagnostic runtime, not for the guarded v9 memory configuration: `results/boom_final/windows_rx570/hybrid_final_ACTUAL_GENERATION.json` sha256 `d999c0529266627bcac178789b5c54a9efe8e4605794fdf93e04bb0631573f1e` and `results/boom_final/windows_rx570/hybrid_final_VISION_SMOKE.json` sha256 `889272718a11250ff7ec8d0a2dff1306d0c696b6757f9e2993bb4cc399bbf7f0`. Fixed short API probes produced coherent text (`Speculative decoding is a technique that uses a small, fast draft model...`), Python code (`def square(x): return x ** 2`), Russian and Polish quantization explanations, and a synthetic vision answer (`Dominant colors: red, blue, white. Contains text: Yes.`). These are real production-GGUF executions with mmproj, useful as usability/quality smoke evidence; they are not memory-gate, speed-gate, vision-quality benchmark, or v9 telemetry evidence.

## Exact source provenance in this checkpoint

- integration branch: `devin/boom-final-integration-b65086`, PR65
- use `origin/devin/boom-final-integration-b65086` as instructed below when it carries the exact validated patch hashes; the exact commit SHA is reported in the PR/session checkpoint because a handoff file cannot contain its own commit hash. If PR65 is still paused at the older pushed SHA, apply the coordinator-supplied offline patchseries/bundle first and verify the announced checkpoint SHA before building; do not build the stale pushed tree as if it were v9.
- pinned llama.cpp: `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
- canonical patch sha256: `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`
- canonical tree manifest sha256: `61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9`
- additive runtime rollup patch used by the exact build: `runtime/boom_final/patches/llama-pr65-io-vkalloc-expertpipe-qd2-splithead-rollup-v9.patch`
- additive patch sha256: `8b4d48459ff9a0c8e1f9636e7ec4daaefd4f3fcf1c1abf058d6e3db798e6e4a2`
- additive final tree manifest: `runtime/boom_final/patches/IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_RUNTIME_TREE_MANIFEST_V9.json`
- additive final tree manifest sha256: `d0d22948328e5fee784318f0d950a918710105f21a53c82ba1da7a2264738879`
- component I/O-only validation artifact: `results/boom_final/PACED_IO_VALIDATION_V4_LINUXCPU.json` sha256 `3a1addb35383dea64240317e0cdd22d5ca1d691028ad6456d6ecf327fb6016bb`
- component Vulkan allocator validation artifact: `results/boom_final/vk_alloc_ledger_v1/validation.json` sha256 `a931e32f4aa5cef40a505444bc4f25c7f8a714269fca01acf0aedcfad30c014c`
- component expert-upload pipeline validation artifact: `results/boom_final/expert_upload_pipeline/expert_upload_pipeline_validation_v3.json` sha256 `efe5a475a1de435c27ee6aab8f0cba72f2cfa5e62df279e1ad7d970b8a5ba5fe`
- combined integration validation artifact: `results/boom_final/IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_VALIDATION_V9_LINUXCPU.json` sha256 `999edd1c1ce217b489a3d093ff4451e2f6812feeac9311cd38b23b4dbfa62bb6`
- target model sha256: `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`
- complete mandatory package: `19,761,910,616 B` including vision mmproj `614,194,528 B`; mmproj sha256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- release manifest: `results/boom_final/release_boom_final_20261212_c_manifest.json` sha256 `62f99d00682bdc89ab34dac8c4332d2d86bc1704e975778941b2e0ae7d0a309a`; asset verification sha256 `b322a223264af590062498b0d663876730cf5225710b01f3a30d0afdf53ad234`; fresh download verification sha256 `f30162dd38c9b43ac596820dc4d7e754c493cdad9ff24be32c9fdbce6af74668`

v9 is a single additive rollup against the canonical patched tree. It includes all rollup-v7 components (central paced I/O, GGUF accounting, Vulkan allocator ledger, default-off expert-upload pipeline, default-off pairwise QD2 parallel-read producer) plus passive backward-compatible split-head support (`output_hi`/`output_lo` contiguous concat). Ordinary `output.weight` models use the unchanged standard path, so owner cache1024 baseline evidence remains valid as a control. The paced implementation is centralized in `ggml-base`, so GGUF metadata reads and `llama_file` reads share one process-wide no-catchup pacer and ledger counters. Coordinator-independent validation of exact v9 passed forward apply, reverse dry-run, 61/61 exact tree hashes, full Linux CPU compile, and one-token CPU smoke byte-identical between the standard production model and a freshly regenerated production-shape split GGUF. Fresh v3 production-shape validation passed exact preservation of all 841 non-output tensors/KV and stdout equality; the diagnostic GGUF was deleted after validation and is regenerable. Split-head v3 uses `build_lora_mm` per half, correcting the v2 scale/precision-policy gap; output-targeting LoRA already fails closed because `output.weight` is absent in split models. Exact v9 now has independent Linux Vulkan compile PASS (`results/boom_final/qsa_packed_1797112337/rollup_v9_vulkan_compile_validation.json` sha256 `1bd67dd652f86182fe3019ab44d46850b4dd7f20c1886c711957dcda852255f8`) with exact chain-of-custody, 61/61 tree hashes and all shader families generated; this is compile evidence only, with no Vulkan runtime execution, Windows compile or RX570 run. mmap/page-fault traffic remains outside the I/O ledger, PDH remains mandatory for physical-device proof, and split-head target speed is unmeasured. Treat this as a reproducible diagnostic build, not GO.

## Exact pinned Windows build for ChatGPT/KaroX

Run in PowerShell on the owner machine. Use fresh E: paths so the working owner runtime remains untouched.

```powershell
git clone https://github.com/Yahor777/qwen4-boom.git E:\qwen4-boom-pr65
cd E:\qwen4-boom-pr65
git fetch origin devin/boom-final-integration-b65086
git checkout origin/devin/boom-final-integration-b65086
```

If the coordinator checkpoint says PR65 is still paused at an older pushed SHA, do not build that stale checkout. Copy the coordinator-supplied bundle to `E:\qwen4-boom-assistant\pr65-local.bundle`, then use it because bundle refs preserve exact commit hashes (`git am` of the patchseries is review/fallback only and does not preserve committer timestamps or commit hashes):

```powershell
git fetch E:\qwen4-boom-assistant\pr65-local.bundle HEAD:refs/heads/pr65-exact-local
git checkout pr65-exact-local
git rev-parse HEAD   # must equal the coordinator-announced checkpoint SHA
```

Then build either the up-to-date origin checkout or the verified local exact checkout:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -VerifyOnly
powershell -ExecutionPolicy Bypass -File .\build.ps1 `
  -LlamaCppDir E:\qwen4-boom-llama.cpp-paced-v9 `
  -BuildDir E:\qwen4-boom-build-paced-v9 `
  -Clean -Jobs 4
```

Required build output: `E:\qwen4-boom-build-paced-v9\qwen4-boom-build-info.json` must contain the two patch hashes above and `additional_tree_exact_match=true`. `start.ps1` refuses unversioned binaries.


Publication note: this handoff is not self-pinning because a committed file cannot contain its own future commit hash. Use the exact current PR/session checkpoint SHA announced by the coordinator (currently the PR65 head in the immediate handoff message), not any older SHA quoted in historical notes. The probe health wait is bounded at 600 seconds by owner release priority; if it times out, record the guard/server logs as failure evidence rather than silently extending the run.

## Matched A/B commands, cache1024 first

Terminal 1, canonical paced build at the measured 800 MB/s rate:

```powershell
cd E:\qwen4-boom-pr65
powershell -ExecutionPolicy Bypass -File .\start.ps1 `
  -BuildDir E:\qwen4-boom-build-paced-v9 `
  -WeightsRoot E:\qwen4-boom-models `
  -Port 9940 -NoVision -GpuLayers all `
  -MoeCacheMiB 1024 -MoeCacheCpuShare 0.0 `
  -ContextPerSlot 512 -Parallel 1 -Threads 4 `
  -Batch 2 -MicroBatch 2 `
  -CacheTypeK q8_0 -CacheTypeV f16 `
  -LoadMode dio -IoMaxBps 800000000 `
  -PhysicalDiskMaxBps 1400000000 -PhysicalDiskInstance '2 E:' `
  -GuardOutputDir E:\qwen4-boom-assistant\paced-v9-a800
```

Terminal 2 after the server starts loading (same fixed prompt for every A/B run):

```powershell
cd E:\qwen4-boom-pr65
python runtime\boom_final\tools\short_generation_probe.py `
  --base-url http://127.0.0.1:9940 `
  --output E:\qwen4-boom-assistant\paced-v9-a800\short_generation.json `
  --wait-health-seconds 600 --max-tokens 6
```

Stop the server with Ctrl+C in terminal 1 only after the probe exits. The probe records both `accepted_output_tokens_per_second_end_to_end` (includes prompt processing/transport wait) and `accepted_output_tokens_per_second_server_decode` (matches the owner `predicted_per_second` diagnostic anchor); do not mix them in A/B comparisons. Then compare the owner working fallback `E:\Qwen4-Boom-Today.cmd` using the same conceptual short request, without editing or overwriting it.

For the 1.4 GB/s comparison run, repeat terminal 1/2 with only these changes:

```powershell
-IoMaxBps 1400000000 -GuardOutputDir E:\qwen4-boom-assistant\paced-v9-b1400
```

and output `paced-v9-b1400\short_generation.json`. Expected interpretation: because synchronous expert-size random QD1 reads measured only about 885 MB/s on the owner SSD, the 1.4 GB/s run is primarily a control for whether the 800 MB/s limiter itself is binding; it is not expected to reach 1.4 GB/s expert streaming without deeper queueing/pipelining.

After the pipeline-off cache1024 control exists, run the opt-in pipeline diagnostic at the safer 800 MB/s rate by changing only the server command:

```powershell
-ExpertStreamPipeline -GuardOutputDir E:\qwen4-boom-assistant\paced-v9-pipeline-r800
```

and output `paced-v9-pipeline-r800\short_generation.json`. Compare it only against the matched cache1024 pipeline-off 800 MB/s run. The pipeline is default-off and remains a cloud-validated diagnostic, not target evidence. A bounded artifact comparator is included:

```powershell
python runtime\boom_final\tools\compare_guarded_ab.py `
  --a E:\qwen4-boom-assistant\paced-v9-a800 `
  --b E:\qwen4-boom-assistant\paced-v9-pipeline-r800 `
  --out E:\qwen4-boom-assistant\paced-v9-pipeline-vs-a800.json
```

Use `server_decode_tps_ratio_b_over_a` for decode critical-path comparison and `end_to_end_tps_ratio_b_over_a` separately; `content_sha256_equal` and `stream_upload_fnv1a64_equal` should be true for the fixed greedy short prompt. Comparator v2 sha256 `78b0ce39f7bb305d5a355982260e99c8b813a9fc57da47a69bf0554f58226887` also reads `expert_stream_stats.json` (now emitted by `start.ps1` through `LLAMA_BOOM_EXPERT_STREAM_STATS_JSON`), compares stream/pacer ratios, and derives coverage/PDH cross-checks. Coordinator synthetic fixture smoke passed; PowerShell syntax was not locally executable because `pwsh` is absent. Runtime worker static review `results/boom_final/qsa_packed_1797112337/pr65_owner_ab_harness_review.json` sha256 `c6cb489983fc54615862cf23257b4dfce4d37a03b2722969c6a67fe2e22ad768` is AUDIT CLEAN: stream-stats wiring, provenance fail-closed chain, per-run env/ledger isolation, and comparator v2 are correct. Interpretation caveats: `expert_stream_stats.json` exists only after graceful shutdown; absence after hard-kill/crash is missing evidence, not zero traffic. `stream_read_bytes_minus_paced_read_bytes` should be positive because pacing includes initial GGUF/PLE traffic; negative is an anomaly. PDH fields are system-wide and depend on correct `PhysicalDiskInstance`; affinity `0,1,2,3` still needs one-time HT topology verification.

Only after the matched pipeline-off and pipeline-v3 runs exist, run the optional QD2 producer diagnostic at the same safer 800 MB/s rate by changing only the server command:

```powershell
-ExpertStreamPipeline -ExpertStreamParallelRead -GuardOutputDir E:\qwen4-boom-assistant\paced-v9-qd2-r800
```

and output `paced-v9-qd2-r800\short_generation.json`. Compare it against the pipeline-v3 run, not against pipeline-off:

```powershell
python runtime\boom_final\tools\compare_guarded_ab.py `
  --a E:\qwen4-boom-assistant\paced-v9-pipeline-r800 `
  --b E:\qwen4-boom-assistant\paced-v9-qd2-r800 `
  --out E:\qwen4-boom-assistant\paced-v9-qd2-vs-pipeline-r800.json
```

QD2 is default-off, adds about 2.10-2.12 MiB pinned staging plus one mostly I/O-wait helper thread, and is cloud-inconclusive: faster unpaced on T4 but neutral under the cloud 800 MB/s paced control. Its only target value is testing whether owner SSD QD1 latency/throughput is the bottleneck; it is not a strict-gate optimization proof.

Do not run the two servers concurrently. Do not use `-AllowUnguarded`. Before the first run, verify the physical disk instance and HT/core topology once:

```powershell
Get-Counter '\PhysicalDisk(*)\Disk Bytes/sec' | Select-Object -ExpandProperty CounterSamples | Select-Object InstanceName
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
```

If `PhysicalDiskInstance '2 E:'` is wrong on the machine, pass the correct E: instance shown by the first command; do not disable fail-closed disk telemetry. Affinity `0,1,2,3` assumes standard HT pairing (`0/1` core0, `2/3` core1); if topology differs, adjust the affinity mask before making any 2-physical-core claim.

Optional bounded SSD queue-depth calibration, separate from inference and reported separately (compile once, then run against the same model file; it reads but does not modify the model):

```powershell
cd E:\qwen4-boom-pr65
cl /std:c++17 /O2 /EHsc runtime\boom_final\tools\direct_io_qd_benchmark.cpp /Fe:direct_io_qd_benchmark.exe
.\direct_io_qd_benchmark.exe --file E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf --out E:\qwen4-boom-assistant\direct_io_qd.json --bytes 1351680 --align 4096 --iters 256 --seed 12345 --qds 1,2,4
```

The exact command contract is `results/boom_final/direct_io_qd_benchmark/direct_io_qd_commands.json` sha256 `7b4164afddd8b945d8d15b0f5021b1a83326fcf0f5ec88440be9e4b216a4f32a`; source sha256 `8a46ccfd6611276d4d4464251644db7099ac1aee7adab582a4e1c0c46fe7c42d`. Cloud Linux/T4 artifact is only a diagnostic reference, not owner-SSD evidence. Coordinator independently compiled the Linux source and ran an 8-iteration smoke successfully.

After a successful cache1024 telemetry pair, the next memory-placement probe is cache2048 at the safer 800 MB/s rate. Repeat terminal 1/2 with only:

```powershell
-MoeCacheMiB 2048 -IoMaxBps 800000000 -GuardOutputDir E:\qwen4-boom-assistant\paced-v9-c2048-r800
```

and output `paced-v9-c2048-r800\short_generation.json`. Do not probe 3072 MiB until cache1024/2048 allocation ledgers show device and resident-memory headroom. New segmented replay makes cache scaling a first-order practical probe rather than a negligible policy tweak, but cache2048/3072 remain diagnostics, not sufficiency claims.

## Runtime/context validation integrated from worker lane

PR67 artifact set cherry-picked into PR65 at `73ba2c2`: synthetic Linux CPU correctness-only validation passed 10-slot independence (70/70 exact), deterministic repeat, and exact fail-closed context budget accounting (69,838,724 B tiny fixture). Decode-time partial rollback is architecturally unavailable in hybrid memory (`seq_rollback_max=0`); rollback-dependent speculative flows must not assume it. These are not target performance or production-quality results.

Streamed-expert upload synchronization contract cherry-picked at local integration commit `f0ac327`: `results/boom_final/qsa_packed_1797112337/streamed_expert_upload_sync_contract.json` sha256 `4bfd8e84b72a04be67953386fd6df32578728f3d9a75dc8e037b6d353c9fdc57`. It makes host-stage sync-on-reuse, slot-map ordering, eviction-of-inflight hard failure, cleanup synchronization, and pinned-staging RAM attribution mandatory for any future pipelined upload optimization. Vulkan unpinned fallback is internally synchronous; pinned host memory is the real async exposure. This is a correctness contract only, not a speed improvement.

Threaded-producer audit cherry-picked at local integration commit `9ff32dd`: `results/boom_final/qsa_packed_1797112337/threaded_producer_streaming_audit.json` sha256 `bf4393496e3b8631c533441a02c218ea0e71fc0d8d4de54a7c8bc40f89382c81`. It says a current-layer-only disk-read producer is correct in principle if file-position state is isolated or mutexed, the producer never touches ggml, exceptions join before slot-map publication, and each stage buffer is refilled only after its own GPU-copy completion. A single synchronous producer remains QD1; it overlaps disk with upload but does not prove queue-depth scaling.

Expert-upload pipeline v3 is integrated as a v7 component retained in rollup v9, default-off opt-in diagnostic only. The worker patch is `runtime/boom_final/patches/llama-pr65-expert-upload-pipeline-v3.patch` sha256 `5649a7151539bb5d079605c17eadf4dc6a569d9983491da7aa8fe52559cd3760`; coordinator-independent git apply/reverse and Linux CPU compile passed, and the worker Vulkan compile passed. On the non-target Linux/T4 diagnostic, cache1024 repeat means moved from 2.9233 to 3.4700 forward-shaped tokens/s (+18.70%) with exact stdout, exact uploaded expert payload FNV1a64, exact read/upload bytes, and exact hit/miss counts. Corrected attribution is important: pipeline2 n12 read time 4.622s, true submit 0.0386s, event sync 0.137s; the earlier submit-bottleneck claim was diagnostic-hash contamination and is retracted. Thus the pipeline removes unpinned synchronous staging and overlaps reads with transfers, but the dominant remaining expert-streaming term is disk read. It does not reduce compulsory bytes and is not a 100 tok/s route.

Parallel-read acceptance matrix cherry-picked at local integration commit `d779f21`: `results/boom_final/qsa_packed_1797112337/parallel_read_producer_review_matrix.json` sha256 `1795c574c4558430790df35485744eef33e17fbd099be4ef293f0b23baa02492`. It is the controlling review checklist for any QD2/producer patch: pure I/O parallelism only, no shared positional cursor, blocking reads outside the issuance mutex, per-stage completion before reuse, completion consumption before slot-map publication, exact output/FNV/ledger equality, and thread/stack/handle RAM attribution.

QD2 parallel-read v2 is now integrated as a v7 component retained in rollup v9, default-off opt-in diagnostic only. Worker patch `runtime/boom_final/patches/llama-pr65-expert-parallel-read-qd2-v2.patch` sha256 `3785dfbd3925e4847ecf52540568e3f875b96569b4b0b2c0db6bbe92d1cbbb26`; summary `results/boom_final/expert_parallel_read_v2/summary_v2.json` sha256 `cf94334fb0616879b120be31089fc616f6ddd9f61f57529a1249368e1b1a0e26`; coordinator validation `results/boom_final/IO_VKALLOC_EXPERTPIPE_QD2_VALIDATION_V7_LINUXCPU.json` sha256 `d39ecea5782e6d02e87470248df8fa116395ef771d761333477fbcd7f2fba154`. Exactness passed stdout/FNV/bytes/hit-miss equality and greedy math/code/RU/EN plus owner-shaped b2/ub2 stdout parity. Runtime evidence is inconclusive: cloud/T4 n32 means 346.857 ms/token pipeline-off, 289.833 pipeline-v3, 245.446 QD2 unpaced, but 304.950 pipeline-v3 versus 305.599 QD2 at 800 MB/s pacing. It must be tested on target only after pipeline-off and pipeline-v3 cache1024 controls.

Production Vulkan op-profile fragment cherry-picked at local integration commit `a5f50f3`: `results/boom_final/expert_upload_pipeline/VKPERF_DECISION.md` sha256 `bb5eb957b8a1bbeec771ac69a579dd9e04448097a1fc229f6c647370b2c5e198` and parsed rows sha256 `c31a1dd73bf67bdcf84b91a12c6289ab54fa66911547cd611ffdbf1a396dbebc`. It is a synchronized cloud/T4 diagnostic only, but it prevents a disk-only interpretation of the remaining wall: output head alone measured about 8.316 ms per output position in the tiny fragment, with dense non-ID matmul and recurrent/nonmatmul work still material. Therefore queueing/overlap is only the immediate diagnostic lever; even after expert I/O is hidden, dense kernel efficiency and output-head cost remain practical blockers for the 10 ms/output target.

Rollup-v9 I/O coverage and telemetry audit is integrated as `results/boom_final/qsa_packed_1797112337/rollup_v9_io_coverage_telemetry_audit.json` sha256 `cbf082ef14a9a15594e9486bea48ba640614b2caac4daa9c5e2922b8a69f84b3`. Verdict: audit clean, no concrete bug and no fail-closed recommendation. It enumerates eight read paths: GGUF initial load, POSIX direct/stdio, Win32 direct/buffered, streamed expert fills including QD2 producer, and PLE lazy rows are centrally paced/accounted; the only intentional exclusion is mmap page-fault traffic of resident non-expert weights, explicitly documented as a one-time cold-load boundary. Owner A/B therefore must use identical prompt seeds/lengths so upload FNV1a64 is comparable, cross-check `paced_read_bytes` versus `stream_read_bytes`, record `paced_wait_nanoseconds`, and use PDH PhysicalDisk deltas on the exact NVMe device because application request bytes are not kernel proof of physical sectors. No-catchup pacing is safe by construction, alignment padding is conservative (overcharges rather than undercharges), EOF/EINTR handling is fail-closed, and mutex serialization of the shared pacer is required semantics under QD2.

## Measured I/O ceiling interpretation

The cache1024 diagnostic is expected to be disk-bound before any 100 tok/s claim is possible. The corrected owner fallback trace gives logical expert misses of about 181.56/147.06 MB per token for run1/run2 at 1 GiB cache. Even if every byte were perfectly physical-device efficient and perfectly overlapped, 800 MB/s would bound cache1024 to roughly 4.4-5.4 forward-shaped tokens/s and 1.4 GB/s to roughly 7.7-9.5 tokens/s; the actual 2.03147 tok/s includes additional latency, compute, synchronization and imperfect overlap. The owner SSD microbenchmark makes the high-rate comparison stricter: expert-size random QD1 reads measured only 884.931 MB/s before queue-depth scaling, so synchronous QD1 expert streaming cannot actually reach the provisional 1.4 GB/s budget even if the limiter allows it.

MoE cache banks are device-side VRAM allocations in this integration, not host RAM; only small slot maps are host-side. Therefore cache feasibility is a joint VRAM placement problem with dense core, context, compute and driver/runtime buffers, not a RAM2 argument. Updated segmented replay `results/boom_final/MOE_CACHE_STEADY_STATE_REPLAY.json` sha256 `0056dca3a4c2c3a4941c505e87397a0c718f57d0939b843b2d047b29097e0155` corrects the earlier warmup-dominated floor interpretation: on the target-generated RX570 long trace, ClassLRU128/cache4GiB steady 32-token windows are about 38-51 MB/token and cache5GiB about 24-39 MB/token, versus about 136-184 MB/token at cache1GiB. T4 heldout traces are not target evidence, but multilingual reaches 13 MB/token in the final cache5GiB window. Thus cache scaling can be a several-fold practical SSD/speed lever, yet even joint-impossible cache5GiB does not by itself satisfy 14 MB/token on the RX570 long trace. Speed worker short cold T4 diagnostic independently shows cache1024/2048/3072 logical stream bytes 5.837/3.135/3.037 GB for n32 and unpaced 3.452/6.477/7.024 forward-shaped tok/s. The corrected n128 extension reduces cold-start distortion: cache1024/2048/3072 are 144.77/41.89/32.82 MB per output with hit rates 67.25/90.52/92.57% on a highly repetitive arithmetic greedy workload. A same-size natural-code control in updated artifact `cache_size_io_results.json` sha256 `bfd0414b01550df0e642c46559054c5712d99f9fe8ba4140db6d8aee00bc200e` is much less optimistic: 189.46/118.00/86.76 MB per output at cache1024/2048/3072 with hit rates 59.35/74.68/81.38%. Even cache3072 remains about 6.2x above the 14 MB/accepted-token expert-byte budget before dense/output/PLE/physical amplification. Thus cache scaling is a practical latency/throughput lever and the first matched owner probe after cache1024, but it is not a strict-route solution. Large caches consume the separate 6 GiB VRAM gate before long-context/compute allocations and are not a joint-memory proof. Therefore cache sizing or rate pacing alone cannot reach 100 accepted tok/s; the decisive optimization must reduce expert bytes at the source, make hot bytes truly resident within the memory gates, or increase accepted output per expert-scan byte without counting rejected drafts. Near-term pipelining can attack the latency/overlap loss, but not the compulsory-byte wall. Expert-payload interleaving is now a documented contingency rather than an active lane: `expert_payload_layout_analysis.json` sha256 `21598e1c48cfc9c24b15378a46b19f9b805598452660ea163653d43a81380b33` confirms fused gate_up/down are exactly two reads per miss and estimates only about 5.1% contiguous-layout upside from the cloud payload probe, so the format/tooling cost is not justified unless owner Windows separated-read measurements are much worse.

Non-target cloud/T4 production diagnostics already localize the same critical path and must not be quoted as RX570 proof: streamed greedy decode was 444.8 ms/token while measured GPU kernel time was about 65 ms/token; hostcache had the same 6495/4318 hit/miss sequence but 73.5-84.2 ms/token and about 23.9 ms/token GPU kernel time. Streamed logical expert reads averaged about 166.8 MiB/token, with roughly 267 read requests/token because nearly every missed expert requires separate gate/up and down tensor reads. This means the immediate wall is serialized expert-miss servicing plus synchronization, not dense GPU kernels alone; however, even perfect removal of all non-compute stall at the streamed 65 ms/token kernel cost would cap near 15 tok/s before disk bytes, and hostcache-like 23.9 ms/token kernels would cap near 42 tok/s before the memory-gate violation is addressed. Thus pipelining is a practical diagnostic optimization, not a route to 100 tok/s by itself.

Coordinator cache-policy replay is now committed as `results/boom_final/MOE_CACHE_POLICY_ONLINE_REPLAY.json` sha256 `f85ac3e2a7e65c1c9eec863505ee01c79891b125dcddc2c31b230977147d24a6`, reproducible with `runtime/boom_final/tools/simulate_moe_cache_policy.py` sha256 `b8999326e51d66238ead4f8ac8d0d40679d83887f2dbdde8314335715ce1fa31`. Exact ClassLRU replay on the owner fallback trace changes little with CRF half-life: about 163.39/165.27/165.73 MB per decode token at 1 GiB for half-life 32/128/512 versus 175.97 for simple LRU, and about 100.70/101.58/101.58 at 2 GiB versus 90.73 for simple LRU. Same-trace frequency hotsets are oracle-misleading: first-half to second-half coverage is only 10.9% at 1 GiB and 18.8% at 2 GiB. Therefore no cache-policy patch is currently justified; ordinary online tuning is not the next speed lever. The practical runtime lever remains measured queueing/overlap, while the strict-gate lever remains source-byte reduction or accepted-token amortization.

## Dense-scan quantization research checkpoint

Static coordinator ledger `results/boom_final/DENSE_SCAN_QUANT_FRONTIER_STATIC.json` sha256 `536e9e9fa508fea951fbac01a09f4ba9f3c1a4effcf3cf21fe616696edebc5b9` lists 1693.45MB/token dense/output/router/shared-expert scan, excluding routed experts, token-embedding row lookup, MTP and sparse PLE traffic. Quality worker groupwise downstream screen is now complete: `results/devin2/cascade/DENSE_NONEXPERT_SENSITIVITY.json` sha256 `a5c7a766cb5bc10f273fd035af5edb4c70fbe3397477e2259b0b719b352ede15`, with bit-deterministic eval jitter exactly zero. Free/near-free single-group candidates are hc_down_inject q8->q4 (`85.2MB`, delta `-0.004`), router f32->q8 (`61.6MB`, `-0.005` but flip-rate caveat), shared_expert q5->q4 (`15.7MB`, `-0.006`), and attn_q q6->q4 (`43.3MB`, `+0.0006` mean but Polish `+0.022`). Moderate-cost groups are attn_output `+0.0084`, attn_qkv_gate q4->q3 `+0.009` mean/Polish `+0.031`, and ssm_out `+0.005`/Polish `+0.029`. hc_up q6->q4 fails decisively (`+0.064` mean, Python `+0.144`). Combined free-savings potential is only about `205MB/token` (`12%` of dense scan), attribution-only with combinations untested; negative deltas are systematic interactions, not improvements. This is useful component evidence but far below the 60%+ dense-scan reduction required.

Routed-expert low-bit compression is now the central byte frontier rather than dense-only tuning. Production expert payloads are uniformly q3_K at `1,351,680B` per expert read. Coordinator static artifact `results/boom_final/EXPERT_LOWBIT_BYTE_FRONTIER.json` sha256 `32e4bcf675ef7ef7867fdc3f9b8b2e0b47b0f5cf1983c71399fc7773affe3171` gives exact type scaling: q2_K `1,032,192B` (`-23.6%`), IQ2_XXS `811,008B` (`-40.0%`), IQ1_M `688,128B` (`-49.1%`), IQ1_S `614,400B` (`-54.5%`). Even with cache5GiB high-end `39MB/token` and ideal batch3 unique-ratio accounting, q2/IQ2 do not robustly reach `14MB/accepted token`; IQ1-range is the first arithmetic that approaches it, but required mean accepted positions in batch3 are about `2.93/2.61` for IQ1_M/IQ1_S before all other traffic and overhead. Runtime worker audit `results/boom_final/qsa_packed_1797112337/expert_lowbit_vulkan_rx570_audit.json` sha256 `48bd0f71856d5c6dcf001e9def50569b53e317b9d1216016603bdb7e32a1f1aa` says all four low-bit types have complete Vulkan mmv/mmq/mul_mat_id pipeline coverage, batch-1 decode does not require Polaris-missing integer dot product, and there is no quality-independent runtime rejection; residual risk is register pressure/occupancy on GCN4 and T4 cannot predict RX570 path selection. Quality worker captured-state screen `results/devin2/cascade/EXPERT_LOWBIT_CAPTURED_SCREEN.json` sha256 `76944fc7475b4e60ade10c8cf1802bc968727ea0d90a83a3df2adc1561698ad3` is now integrated: production q3 requant weighted relL2sq `0.03328`; all-q2 `0.12447`; asymmetric gate_up-q2/down-q3 `0.06489` is better than gate_up-q3/down-q2 `0.09337` because down projection is more output-critical, but exact byte arithmetic is only `1,138,688B` per expert read (`-15.76%` vs production) versus all-q2 `1,032,192B` (`-23.64%`); IQ2_XXS `0.15931` is dominated by q2_K even with genuine imatrix; IQ1_S `0.32968` is catastrophic and IQ1_M tooling is absent. Downstream verdict is now decisive in `results/devin2/cascade/EXPERT_LOWBIT_DOWNSTREAM.json` sha256 `49a6725151292abadfb8e8198bb5c7a6c7de4e1f7f992e5b31d6a6ab093dd411`: production baseline mean KLD `0.2013`; all-q2 `0.4767` (`+0.2754`) and gate_up-q2/down-q3 asymmetric `0.3696` (`+0.1683`), both catastrophic across English/Polish/Russian/code. IQ1/IQ2 homogeneous lanes remain correctly declined: IQ1S catastrophic in captured-state and IQ1M absent in tooling, IQ2XXS dominated by q2K, and the reverse asymmetric is worse. Final consequence: tensorwise routed-expert low-bit requantization is closed as a quality-preserving path; the IQ1-range byte arithmetic that approaches 14MB/token is quality-unreachable, and expert SSD bytes cannot be materially reduced by tensorwise requantization alone. Runtime worker packaged a speed-only one-layer q2_K repack diagnostic, and coordinator completed the production-shape validation after correcting the tool type table: `results/boom_final/expert_q2k_speedprobe_production/PRODUCTION_Q2K_SPEEDPROBE_VALIDATION.json` sha256 `b12b5d4be2079980b8774eecdc5d6f362f321f885c76671d9df1ea37bb409a5a`; final tool sha256 `e226dad69973efb55eeff183e01892ac9c3b409fd00c45e55afa5cfe9e6c6005`, verifier sha256 `56c6b9e2e86eb1b75a38913bd5ad1e3e6a19f06613782ead842c6ff51c74098f`. Production repack output sha256 `bc321f7940701a61a5ad7f8850fcb0e387c5bfe92fe8798e6a002c01cd6d6a34`, 19,065,927,160 B versus source (`-81,788,928 B` for layer0 only), with all 840 non-target tensor payloads byte-identical across 18,790,683,992 compared bytes and KV equal. CPU load smoke executes the q2_K path, but generated `2+2=2` versus baseline `2+2=5`, reconfirming that this is a kernel/occupancy probe with expected quality damage, not a quality candidate. Production byte math exactly `1,351,680 -> 1,032,192 B` per expert miss (`-23.64%`). Diagnostic GGUF deleted after validation; regenerable. This was the highest-value representation lane, but downstream evidence now closes tensorwise requantization; no broad low-bit expert surgery is justified.

## Compact student / compact core final measured frontier

`results/devin2/cascade/STUDENT_DIRECTION_FALSIFICATION.json` sha256 `d04a11198bb1495596798648ff72051bf34a13a667fb7dcac507d1d75092e7cf` now contains the corrected final student map. The original strong closure was partly wrong because the residual path had dead zero gradients; with live residual, bank16+routing+residual beats byte/param-matched dense8192 by `0.08-0.10` relL2sq at matched steps, and data scaling works (`0.2787` at 16.6K rows/3000 steps -> `0.2301` at 88.5K rows -> `0.2168` at 110K rows/6000 steps). Nevertheless returns diminish sharply, estimated asymptote is only about `0.20-0.21` over a 3-layer proxy window, natural-language tails are fatal (English val mean `0.484`, p90 `0.912`), and compounding over 40 layers remains unusable for BF16-like quality. Correct interpretation: architecture identification improved, but compact student at the tested byte scale is closed as a gate-quality path; no further blind training restart is justified.

## Phrase/block-memory research lane closure

`results/boom_final/PHRASE_BLOCK_MEMORY_RESEARCH_LANE.json` sha256 `671271af3617aa79df076366fe7d945301a264c22b13a5303288bc434dd72cc3` integrates the owner arithmetic continuation and independent checks. Literal phrase-address memory is exact only as a retrieval prototype, with no semantic/generalization evidence. Block-memory arithmetic has attractive scan/memory algebra but decisive quality support is absent: shared nonlinear bank oracle sha256 `bbce8201137cd9b08618843b453539bbdeffe5f66fcff535415885191680ead5` closes the tested family negatively, and block-memory oracle decision sha256 `a82f6c10842d9c76a97f4ba34bf8948d857bfdee22a2aef8aa36c7b006a12d1f` says the owner-specified bound is mathematically valid but vacuous on production captures (`mass_bound ~1`, tightness hundreds-to-tens-of-thousands too loose). Heuristic exact omitted mass is nonzero but uncertified (top8/16 mean about 2.5-3.5%, p90 7-8.5%; actual value error grows with depth). Therefore this lane remains a negative/heuristic research ledger only: no production candidate, no training restart, no strict-gate claim.

## Dense packed-compute microkernel diagnostic

Speed worker artifact `results/boom_final/dense_packed_compute/DECISION.md` sha256 `546b11f94ed63899a707e867e7165e17bcaee4f0caefbe6173f1fa115d725513`, manifest sha256 `727e4c5dccfae7ffe49484a11b7c3c6dd8ca0ea644364601aa4e624a7dcd7974`, summary sha256 `c5f71132f78cec2758997bc2c215e17a964b52fbd2b9a3bb4aa39de16df3f1a6`, is integrated as diagnostic-only evidence. On synthetic random q4.5 weights/T4, batch1 specialization plus bit-magic nibble conversion materially reduces isolated GEMV time: qkv `136.336 -> 74.721 us`, output head `1900.818 -> 1263.951 us`, attn_q `98.199 -> 57.642 us`; large matrices approach memory-scan controls. A naive dense-GEMV-only model gives `9.565641 ms/token` (`104.54 tok/s` kernel-only arithmetic ceiling, `1,195,868,160 B/token` scan), but this explicitly excludes attention/GDN state, experts, PLE, dependency bubbles, sync, sampling, cold cache, quality, owner RAM/VRAM/SSD gates and all RX570/Windows evidence. Correctness is fp32 spot-check only (`~1e-7..9e-7`), not production bitwise equality. No canonical integration.

## Output-head and accepted-token research checkpoint

Kernel-frontier artifact cherry-picked at local integration commit `5a9dbda`: `results/boom_final/output_head_kernel_frontier/output_head_kernel_frontier.json` sha256 `59dabfdcff4fa821d896413a43b24ea04c3b76caf5172384f2a89614ba7f0b0b`. On non-target T4 exact output-shape diagnostics, q8_0/q5_0 do not beat production q5_K (mean ms/output q5_K 2.623, q8_0 3.525, q5_0 2.900; q4_K 2.083 and q4_0 2.127 are fastest but carry quality cost). Therefore the simple-dequant output-head speed hypothesis is closed negative; no q8/q5_0 model surgery is justified by kernel speed.

Final output-head downstream artifact cherry-picked through `ee4e19b`: `results/devin2/cascade/OUTPUT_HEAD_FREQTIER_DOWNSTREAM.json` sha256 `340435b0ca48fb49dc4df001201f70f1ca71be4620bed130387783b0e5bd059e`. The solver point is contiguous prefix65536 q5/q4low: mean downstream delta +0.00026 (statistically zero in the paired diagnostic) at 302.842MB versus production q5 349.635MB, saving 46.8MB/token (13.4% of output scan) while using fastest measured q4_K for the suffix. Prefix32768 q4low is +0.00116 at 294.457MB. The Russian-tail mystery is solved as precision-driven rather than geometry-driven: same-geometry q3low Russian cost about +0.021 falls to +0.0037 with q4low; multisegment/scatter geometry remains unjustified. Runtime matrix `split_head_implementation_matrix.json` sha256 `38b95f19977467534f3b5624c452fce7693d9331ec18615c0558214b136f4702` independently selects contiguous split as the only proportionate implementation: concat preserves exact token order with no new Vulkan op. Critical limits remain: this is a requant diagnostic from production Q5, not original-BF16 surgery; every token still scans all logits; split concatenation/runtime equality must be proven; and 13.4% of output scan is only about 2.1% of total active scan, so this is a worthwhile component optimization but not a full-candidate wall solution.

Production-shape split-head validation is now integrated in v9 validation artifact `results/boom_final/IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_VALIDATION_V9_LINUXCPU.json` sha256 `999edd1c1ce217b489a3d093ff4451e2f6812feeac9311cd38b23b4dbfa62bb6`. A fresh post-v3 diagnostic GGUF had sha256 `21eabc85b52542422000d471395aaec402cf3beb73f8112fd77a6c5cdb377ce3`, 19,100,923,448 B versus source 19,147,716,088 B (-46,792,640 B), split row 65536, hi sha256 `7120b69773cb63543e2e456571242602f71e9bd2970549c2ac47b46523f09336`, q4_K lo sha256 `e9c7329af193fbcbf4bd11b05280b72b94bf614e3463ea5ccb3bb9519ce79de1`. Independent verification compared all 841 non-output tensor payloads (18,787,079,512 B) plus KV byte equality: PASS. A one-token v9 CPU smoke produced byte-identical stdout `2+2=5` for baseline and split models. The 19GB diagnostic GGUF was deleted after validation and is regenerable with `runtime/boom_final/tools/split_head_surgery.py` sha256 `2f36f4f19a2b81af8f0f711f8e8243fbf1793855c1879d283d630729def37d4d` plus `q4k_helper`; runtime verification helper `runtime/boom_final/tools/verify_split_head_gguf.py` sha256 `ed73b1efecfd738d6ede76bc8749baa734ff6ae19163ef8ddefa71925dde54eb`. Runtime audit artifact sha256 `a2a2997ec415b61c7d948c87d41e9c6943a6bda9ff5b3fb12a8c9f760c0f61ba` proves multi-GPU tensor-split placement structurally safe for this contiguous concat implementation. Remaining boundaries: no fresh BF16-teacher full quality proof, no Windows compile, no Vulkan runtime execution, and no target speed measurement.

Deterministic regeneration of the diagnostic split GGUF on a Linux build machine, after exact v9 `llama.cpp` has been built at `$LLAMA_BUILD` from source tree `$LLAMA_SRC`:

```bash
gcc -O2 -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/ggml/src"   results/boom_final/qsa_packed_1797112337/q4k_helper.c   -L"$LLAMA_BUILD/bin" -lggml-base -Wl,-rpath,"$LLAMA_BUILD/bin"   -o /tmp/q4k_helper
python3 runtime/boom_final/tools/split_head_surgery.py   Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf   Qwen4-Boom-splithead-pfx65536-q4low.gguf 65536 /tmp/q4k_helper
python3 runtime/boom_final/tools/verify_split_head_gguf.py   Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf   Qwen4-Boom-splithead-pfx65536-q4low.gguf --out split_verify.json
```

Expected regeneration facts for the validated production-shape diagnostic: output sha256 `21eabc85b52542422000d471395aaec402cf3beb73f8112fd77a6c5cdb377ce3`, bytes `19,100,923,448`, delta `-46,792,640`; verifier must report PASS, 841 compared non-output tensors, `18,787,079,512` compared bytes, KV equal. The command is deterministic builder evidence, not permission to replace the owner fallback before matched quality/performance telemetry.

Accepted-token amortization is now the central long-horizon speed lever. Using measured full-width unique routed ratios 1.627/2.063 for batch2/3 and dense scan 1.777 GB, ideal scan per output falls from 2.199 GB to about 1.232 GB at two fully accepted positions and 0.882 GB at three. Those are upper bounds assuming 100% acceptance and ignoring checkpoint/replay/compute/SSD overhead, but they explain why exact multi-token acceptance matters more than small kernel substitutions. Ngram rollback review cherry-picked at `a6617b3`: `results/boom_final/qsa_packed_1797112337/ngram_rs_rollback_review_matrix.json` sha256 `99f4cc2944def650899d7bc17ddc5abadb3af4e2235ec105f81726894a1fd9da`. It says adding NGRAM coverage is architecturally possible only with actual max ngram depth, but rs_replay bitwise equality under changed ubatch composition must be proven before any accepted-token accounting. This is performance/economics research, not a correctness fix. Coordinator proxy `results/boom_final/nonexpert_core_b65086/NGRAM_ACCEPTANCE_PROXY.json` sha256 `e07a37bf719a05dcd1bf5d7ccd81b04351b30cb57a24cdb4bb7b222fd382237f` gives only 1.089 outputs/verification for owner-compatible n1/m1 on heldout natural text versus 1.232 on repetitive train, before rollback/checkpoint/expert costs; it is not a veto because real model output may be more repetitive, but it rules out assuming a large ngram win without measured real-generation acceptance. Final v1 diagnostic artifact is now integrated under `results/boom_final/ngram_rs_replay_diagnostic/`: patch sha256 `c2e21a8b269940817667a0185531b4c74ad1629472f8a9c4821cd16a9aea96b7`, aggregate sha256 `a926adedbd0fb4088df9d9667f453f3f226e861da6dd096b3cc33349d7351f7e`. Coordinator independently verified exact v7 preimages, apply/reverse, and postimage hashes. It is default-off and exact in the tested controls, but natural generated code/math/RU acceptance is only 2/27 and speed is neutral or worse; best-case repetitive output is the only positive arm. Verdict: exact diagnostic, not canonical optimization, not integrated into rollup v9. Owner-shaped ub2 cannot use positive rollback depth under the conservative upstream constraint. Equality-ubatch depth1 forced-reject controls are exact in even/no-trim shapes, while odd/trim shapes diverge under production-default Vulkan multi-column matvec; the same trim case becomes exact with `GGML_VK_BATCH_INVARIANT_MM=1`, and fixed flash-attention split alone does not fix it. Thus rollback replay mechanics are validated in the bounded control and the numerics blocker is batch-composition-sensitive MM. Packaged v2 diagnostic `results/boom_final/ngram_rs_equal_ubatch_v2_diagnostic/` has patch sha256 `47482614c3280844383852f10f6f6df36ae66ac5ce7e07fa9b9dbc3441e219cf`, DECISION sha256 `75e3aacde2a34a66cd5b241523bf0f70c94b555074c22c070155f506acfbe0fe`; full-vocab logits-bitwise composition passes `248320/248320` with `GGML_VK_BATCH_INVARIANT_MM=1`, while default MM fails, fixed FA split alone does not fix it, and rollback r2 outside depth1 remains fail-closed. MM-only cost is neutral in bounded T4 controls (`1.00181x` decode, `0.99292x` prompt), with no RX570 inference. Owner-shaped ub2/b8/depth1 economics artifact sha256 `900cebcc118efe2af5be4c15269d607738900b263bf58159f58d158083a3fe21` is exact in both bounded prompts but upside is small and workload-dependent: repetitive digits acceptance `23/23`, rs/no-spec `1.0878x`; natural code acceptance `0/2`, rs/no-spec `1.0030x`. This remains diagnostic-only and is not integrated into canonical rollup v9.


## Dense mixed-precision paired downstream positive

Quality worker artifact `results/devin2/cascade/DENSE_MIXED_COMBINED_DOWNSTREAM.json` sha256 `15d4c8477fd6cb91ec76ce92beff228e32f7cedaf71ae239e847532d14aa1af8` is now integrated. Unlike the earlier single-group screens, this lane used real packed substitution so quantized bytes execute through actual ggml kernel paths. Best arm C (`hc_down_inject q8->q4` + shared-expert `q5->q4` + router `f32->q8` + attention-q `q6->q4`) saves `205.8MB/token` dense scan and reduces diagnostic GGUF file bytes by exactly `205,783,040` versus production hybrid. Paired BF16-teacher downstream mean KLD delta is `-0.00425` versus production baseline `0.201285`: quality-neutral within the validated systematic-interaction band, with English `-0.00108`, math `-0.00195`, Russian `-0.01107`, Python `-0.01234`, and only a marginal Polish tail `+0.00255` (attenuated versus the single-group `+0.022`). Router caveat is explicit: q8 flips at least one top-8 route in `4.668%` rows with `99.416%` mean overlap, but downstream is unchanged; q4 router remains untested/high-risk. Verdict: first quality-free dense byte reduction with paired downstream evidence, but still not canonical integration or speed proof. It must be rebuilt from original BF16 for any release artifact and measured in the real runtime; interaction with split-head/MTP must not be assumed.

## External MTP sparse sidecar deterministic reconstruction

New artifact directory `results/boom_final/mtp_sparse_reconstruction/` closes the missing-draft blocker. Summary `MTP_SPARSE_RECONSTRUCTION_SUMMARY.json` sha256 `0da92105ec5fc78e33012e932e80bd7a82614f9cdf2461c2662e08157c0295c9`; artifact manifest records all file hashes. Coordinator-authored tools are `runtime/boom_final/tools/extract_qwen4_mtp_sparse.py` sha256 `f86773addd4bc06f603b1fe8b5a424acae7544c3bf246dffaf708b02db65dbab` and `runtime/boom_final/tools/convert_qwen4_mtp_sidecar.py` sha256 `8a6e5eecff47ad2611a793753c94901d02fd32e0ad8b56b3dce92bd15a153b49` (set `LLAMA_CPP_SRC` when not using the default machine path).

Exact reconstruction chain:

```bash
python3 runtime/boom_final/tools/extract_qwen4_mtp_sparse.py /home/ubuntu/models/qwen4-mtp-sparse-hf
LLAMA_CPP_SRC=/home/ubuntu/repos/llama.cpp python3 runtime/boom_final/tools/convert_qwen4_mtp_sidecar.py /home/ubuntu/models/qwen4-mtp-sparse-hf /home/ubuntu/models/qwen4-mtp-converted
/home/ubuntu/build-llama-qwen4-cpu/bin/llama-imatrix \
  -m /home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf \
  -f runtime/boom_final/eval/mixed_activation_calib.txt \
  -o /home/ubuntu/models/qwen4prod_output.imatrix.gguf \
  --process-output --no-ppl -c 2048 -b 2048 -t 16
/home/ubuntu/build-llama-qwen4-cpu/bin/llama-quantize \
  --imatrix /home/ubuntu/models/qwen4prod_output.imatrix.gguf \
  --tensor-type-file runtime/boom_final/quant_recipes/qwen4boom_mtpdraft_q2k_outiq1_embq2k.txt \
  /home/ubuntu/models/qwen4-mtp-converted/mtp-Qwen4-Mtp-Sparse-Hf-BF16.gguf \
  /home/ubuntu/models/qwen4-mtp-full-q2k-outiq1-embq2k.gguf q2_K 16
python3 runtime/boom_final/tools/make_reduced_vocab_mtp_gguf.py \
  /home/ubuntu/models/qwen4-mtp-full-q2k-outiq1-embq2k.gguf \
  /home/ubuntu/models/qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf \
  runtime/boom_final/eval/mtp_reduced_vocab_65536_euro.json
```

Sparse extraction downloads only 33 tensors/`3,751,486,976B` from pinned HF revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; sparse safetensors sha256 `c5293abf626717d339c4fb8b507f1737485cc29edca571b91a0a874c4405ae9b`; extraction manifest sha256 `53e8175e0cf95879ab284a5872efd092b7b22272498ee17ab037066d10a5a04c`. BF16 conversion used `--mtp --fuse-gate-up-exps`; output `mtp-Qwen4-Mtp-Sparse-Hf-BF16.gguf` bytes `3,763,551,776`, sha256 `f6bcffb7dc98c9989bb0fd9c5616a16e9dead2f1ac676e4a4a8e9daa8bfa79b5`. Conversion exact audit `mtp_sparse_conversion_exact_audit.json` sha256 `933ce1097492cf7cab5781a282cf4e1fd6897adf20c451beaccc8ffa898d00af` passes 9/9 dominant direct tensors, 9/9 transformed small tensors, and exact `eh_proj` against pinned HF.
 Sparse safetensors and BF16 GGUF intermediates were hash-verified then deleted locally for disk floor; they are deterministic-regenerable. Converter provenance is now recorded explicitly: llama.cpp HEAD `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, conversion files clean at conversion time, and quantize/imatrix binary hashes are in the summary; `LLAMA_CPP_SRC` is configurable and therefore not self-pinning.

Quantized artifacts now locally available:

- full-vocab draft `qwen4-mtp-full-q2k-outiq1-embq2k.gguf`: bytes `582,872,832`, sha256 `0aeda0320fd21fbb78d370bb890ab52403ba0df430dd36270ef812f2e9865eb0`.
- rv64-europlus draft `qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf`: bytes `510,283,552`, sha256 `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1`; output `[2048,65536]` IQ1_S, embedding full `[2048,248320]` Q2_K, `d2t` I64 length 65536, tokenizer table preserved, fused q2_K expert tensors.

Provenance caveat is mandatory: IQ1_S requires an imatrix, and the original BF16 teacher imatrix is absent. The reconstruction used surrogate imatrix `/home/ubuntu/models/qwen4prod_output.imatrix.gguf` bytes `221,626,848`, sha256 `28ee85f523b22d0f5691bafe12b96289ee4f73cf36b19af1dad5c9a2eb719182`, generated from production q3d6 over `mixed_activation_calib.txt`. Therefore these are deterministic new artifacts, not bit-identical recovery of the deleted historical drafts. Both new artifacts are exactly `6,201,504B` smaller than their recorded deleted counterparts; because the offset is fixed across full and rv64 forms, it is consistent with converter/tokenizer metadata provenance rather than reduced-vocab surgery, but the exact cause remains unresolved.

Runtime compatibility smoke `runtime_smoke_cpu.json` sha256 `7a934800d4c96ee5302f8f0068036393c21960ade0776dd963dfe17ce8880465`: production q3d6 target plus rv64 draft loaded in llama-server. Exact prompt `What is 17 times 23? Answer with only the final number.`; sampling `n_predict16,temp0,top_k1,seed123`. Spec output tokens matched no-spec exactly 16/16 and content was `

391. To calculate 17 times 23, you`; metrics `12` drafted/`6` accepted. CPU hot-cache timings were `10.011` versus `6.539` predicted tok/s, ratio `1.531`, but this is a one-prompt Linux CPU compatibility diagnostic only, not RX570/Windows speed, RAM, SSD, acceptance-generalization or release evidence. The old CPU build asserts with owner-style `ub2`, so the smoke used `ub4` purely for compatibility.

Package arithmetic updated with the smaller deterministic rv64 draft: production hybrid + rv64 + mmproj = `20,272,194,168B` (`272,194,168B` over 20e9). q3d6 finalcandidate + rv64 + mmproj = `19,920,186,176B` (`79,813,824B` headroom) but has lower measured quality than the selected hybrid. Dense-mixed-C hybrid arithmetic + rv64 + mmproj = `20,066,411,128B` (`66,411,128B` over); adding split-head only as pure arithmetic gives `20,019,618,488B` (`19,618,488B` over). These combinations are not candidates because no combined GGUF, paired quality proof, or runtime measurement exists. They do show why a quality-retention plus MTP package lane is now close enough to measure rather than discard.

Speed worker already has the two GGUF artifacts as session attachments and is assigned to run its prepared bounded T4/Vulkan streamed-expert accepted-output-only probe. Do not duplicate that measurement.

## Integrated MTP injection tool

Speed worker artifact `results/boom_final/mtp_integrated_injection/DECISION.md` and tool `runtime/boom_final/tools/inject_nextn_gguf.py` sha256 `8b085016cfb3dfc350d70f997857b7b4cbe109cb4a1530f5c406d40d02d9d154` are integrated as implementation evidence only. The tool injects exactly 29 `blk.40.*` tensors from an external fused MTP draft into a no-NextN target and rewrites metadata 40->41. Synthetic unit test passes byte-exact payload copies; production metadata transform dry-run passes without writing a 19GB artifact. It fails closed for unfused drafts, missing/extra tensor sets, existing blk40, version/alignment mismatch. No real integrated GGUF has been written, and there is no runtime/numerical/speed claim. The reconstructed full-vocab draft above is fused and passes the real-input dry-run against production target: `842` target tensors + `29` injected tensors = `871`, metadata delta `+5B`, estimated output `19,453,450,592B` (`integrated_injection_real_input_dryrun.json` sha256 `525d6c7254eba11bb5f3732309d890fb6193a5831c14dcfc0f3feaa4a11595fa`). No integrated artifact was written; external-sidecar streaming probe remains the priority measurement.


## Integrated MTP + split-head joint artifact created

Coordinator has now created the first real joint artifact, not just an analytic model. Artifact directory `results/boom_final/mtp_integrated_splithead_joint/`; summary `JOINT_ARTIFACT_SUMMARY.json` sha256 `f76f2988a5feacf9902c73a6180a9215db0b3389971bbcfaa32c879d559d8fc0`. First the production-shape split-head diagnostic was regenerated bit-exactly: sha256 `21eabc85b52542422000d471395aaec402cf3beb73f8112fd77a6c5cdb377ce3`, bytes `19,100,923,448`. Then the 29 fused `blk.40` tensors from reconstructed full-vocab draft sha256 `0aeda0320fd21fbb78d370bb890ab52403ba0df430dd36270ef812f2e9865eb0` were injected with `inject_nextn_gguf.py`. Output artifact `/home/ubuntu/models/Qwen4-Boom-splithead-integrated-mtp-q2nextn.gguf` has bytes `19,406,657,952`, sha256 `667c846cacbb22fbb37b8651e9f8f84493e012a7a170030c3fde09ed24e2f416`, and 872 tensors.

Real byte verification passed with new tool `runtime/boom_final/tools/verify_injected_nextn_gguf.py` sha256 `5f14063630c9fdaa44492959ca8069dbbac187d2ff377ab82edc4e7954c4b78d`: all 872 output payloads (`19,395,653,976B` tensor payload) compare byte-exact against the split-head target/draft inputs; metadata key set is preserved except required `block_count40->41`, `nextn_predict_layers0->1`, recurrent false append, and compress-ratio `4` append. Verification artifact `integrated_injection_verify.json` sha256 `2071c7bd509f141c69a5cd91fa754f154697e62818b781ea6b1b5e049a1ecd02`. The intermediate split-head file was deleted after verification for disk floor and is deterministic-regenerable.

Package arithmetic is now exact: joint artifact + mmproj = `20,020,852,480B`, only `20,852,480B` over the 20e9 cap. If dense-mixed-C's exact file delta `205,783,040B` remains quality-neutral in the actual combined artifact being validated by quality worker, arithmetic package becomes `19,815,069,440B` with `184,930,560B` headroom. Runtime correctness is now positive on exact v9 CPU controls: integrated MTP matches the same joint model without speculation exactly on 3/3 math/code/Russian controls at both nmax1 and nmax2 (`integrated_splithead_mtp_exact_cpu.json` sha256 `0b43e2a81fa7c434f89fcbf8f970fb50e8dfa673a014c485d192313c083d13a1`, `integrated_splithead_mtp_exact_cpu_nmax1.json` sha256 `089479329ec583f4c38a51545f19e013a99fdd38b3e748decad372f1ea6c9a32`). nmax2 accepts 16/18/16 draft tokens per 32 outputs and reduces target decode batches from 33 to 17/15/17; nmax1 accepts 13/14/12 and reduces 33 to 20/19/21. Hot-cache CPU speed remains neutral/slightly negative (wall ratio base/MTP ~0.984 nmax2 and ~0.978 nmax1), so this is correctness evidence only. Dense+split interaction is unproven, and no streaming/Vulkan/Windows/RX570 speed/RAM/SSD measurement exists yet. Nevertheless this is the closest complete quality-preserving MTP package lane measured so far.



## DenseC + split-head combined quality gate PASSED

Quality worker artifact `results/devin2/cascade/DENSEC_SPLITHEAD_COMBINED.json` sha256 `22d22aacf64698b6f41740716ab6d759049f8cd51f51a23f88ee22f0f88c39fb`: the actual combined denseC+splithead65536-q4low diagnostic is quality-neutral against fixed BF16-teacher controls. Mean KLD `0.197322` vs production baseline `0.201285` (delta `-0.00396`); per-domain deltas english `-0.00092`, polish `+0.00235`, russian `-0.00915`, python `-0.01259`, math `-0.00175`, json/tool `-0.00172`. Dense groups used real packed ggml execution; output head used the validated f16-effective exact substitution because a single GGUF tensor cannot be mixed-precision. This is a paired diagnostic, not yet a bit-exact release artifact.

Consequence: the integrated joint artifact arithmetic is no longer merely hypothetical. If denseC can be written into the real production-derived artifact with its exact `205,783,040B` file delta, complete package projection is `19,815,069,440B` including mmproj, headroom `184,930,560B` under the 20e9 cap. Vision quantization is optional rather than required. The remaining artifact-production blocker is exact denseC rewrite provenance/implementation, not downstream quality.

## Runtime audit caveats for integrated artifact

Runtime worker artifact `INTEGRATED_MTP_SPLITHEAD_AUDIT_PR65_6DFF292.json` sha256 `9363a0ca3382e13c1348f5ef9d5395a4bfe112f22ed701c94ff61bd45b3261a5` confirms injection metadata semantics and verifier soundness. It supports “runtime-compatible within diagnostic boundary”, with two mandatory caveats: injected `blk.40` tensors are quantized q2_K/outIQ1 draft tensors, so nextn quality means draft quality/acceptance rather than BF16-quality nextn; and owner-shape `-b2 -ub2` remains blocked by verification-width/speculative batch invariants, so current CPU smoke at larger ubatch is not owner-shape evidence.

## Stream-experts tri-state runtime patch

Runtime worker's cleaner external-sidecar fix is cherry-picked as evidence in `results/boom_final/qsa_packed_1797112337/STREAM_EXPERTS_TRISTATE_PATCH_V9.json` sha256 `593821580e4327de` (prefix; manifest authoritative) and `stream_experts_tristate_v9.patch`. Design is tri-state `llama_model_params.stream_experts` (`-1` env fallback, `0` off, `1` on), with external draft forced off. It is compile-validated by runtime worker, apply/reverse exact, default-preserving, and preferred over the tactical process-wide env hack for canonical review. Integrated MTP does not need it because integrated NextN shares target weights and expert streaming semantics.

## DenseC + split-head + integrated-MTP real artifact byte-verified

Artifact directory `results/boom_final/densec_integrated_splithead_joint/`; summary `DENSEC_INTEGRATED_SPLITHEAD_JOINT.json` sha256 `a93fc6a4aec58fc182dd79b5ecdae1ba8fd8c9e3f7a637ce29f8dfe6441aa234`. The real artifact `/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf` now exists: bytes `19,200,874,912`, sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`, 872 tensors. Complete package with mmproj is exactly `19,815,069,440B`, headroom `184,930,560B` under the 20e9 cap.

Construction was byte-exact at every stage. DenseC recipe pack hash `c9452119150f2f23c53a6be6fc422fe2d78176db54b829212e1775e2c8686662`; all 250 packed-file manifest entries passed. Rewrite reproduced denseC bytes `18,941,933,048`, sha256 `d94a057942c1efa99a4a4b5d47432b443911e2374bd55a392683aceb52134276`; tensor census diff versus production is exactly 250 changed tensors and `205,783,040B` (`120` q5_K->q4_K shared expert, `80` q8_0->q4_K hc_down_inject, `40` f32->q8_0 router, `10` q6_K->q4_K attn_q). Split-head output bytes `18,895,140,408`, sha256 `59c943c9ebd85b5b038c6460dc5c94f7c4d533ce5b634ecf40b5f473e03e263b`; split verification PASS compared all 841 non-output payloads/`18,581,296,472B` plus KV equality. Injection verification PASS compared all 872 output payloads/`19,189,870,936B` byte-exactly. Intermediates were deleted only after verification and are deterministic-regenerable.

Quality carryover boundary is precise: denseC+splithead paired downstream gate passed (mean KLD delta `-0.00396`); denseC bytes here are identical to the measured denseC artifact, and real split-head execution is less noisy than the validated f16 diagnostic. No full downstream rerun is required unless runtime/byte checks are anomalous. Integrated blk.40 tensors remain q2_K/outIQ1 draft tensors; they affect draft acceptance, not BF16-quality nextn or target weights.

Runtime worker's resident-blk40 patch is now required for streamed integrated MTP: blk40 experts are kept resident (~264MB once) instead of streamed repeatedly, while trunk experts remain streamed; zero-cache MTP context is permitted only when no streamed expert source belongs to MTP layers. Exact v9+v11+resident+relax Vulkan binary hashes are server `484a81652dade29dfabd81143b986dc2431e42e2907aa157197b9ed912173470`, libllama `9c84b4fb37c783712c59caef29dffdc026a479494af959e7e62053cd6fc05626`, libggml-vulkan `95106320c98ffca4285721e4a24eafb69cd6fd82e261b3955209854b42acf728`. Streaming quick probe completed: exactness PASS, accepted-token economics negative; see next section.

## External MTP accepted-token economics negative; cache/expert bytes now critical path

Speed worker commit evidence `162d017` reports rv64-europlus external streaming MTP exactness PASS but accepted-token economics FAIL in the cache1024 T4/Vulkan diagnostic: no-spec `3.247` accepted decode tok/s and `213.4MB` process-read/output; nmax1 `0.910x` speed/`1.132x` bytes; nmax2 `0.819x`/`1.247x`. Target scans fall but bytes per target scan rise because multi-position verification activates a larger/less-overlapping union of streamed experts. Default-kernel sensitivity corroborates negative economics, though default kernels are not exact. Therefore external MTP is not canonical. The immediate speed critical path is streamed-expert bytes/cache behavior: cache-size sensitivity, temporal/adjacent expert reuse, read amplification, and mechanism ranking. Integrated MTP may differ only by removing draft-resident overhead; it cannot be assumed to solve the target expert-union scaling.


## Integrated MTP streaming quick verdict: exact but speed-negative

Uninstrumented quick probe artifact `streaming_integrated_mtp_probe_uninstrumented_quick.json` sha256 `016dec54222b59a4ffc1a98dd416ae28c25bd94dca741c17a26e48530ae40c49` uses the byte-verified denseC+split-head+integrated artifact sha256 `57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471`, exact v9+v11+resident-blk40+relax Vulkan build, direct-io, cache1024MiB, c1024/b8/ub8, Polaris-like exact controls, one math prompt and 32 accepted outputs. This is a T4/Linux diagnostic only.

Exactness passes: nmax1 and nmax2 token arrays exactly match nospec. Yet accepted-token economics are negative even with resident blk40 draft experts: nospec `2.646` accepted decode tok/s, `283.39MB` process-read/output, `35` target decode batches; nmax1 `2.219` tok/s (`0.839x`), `325.15MB/output` (`1.147x`), `24` target batches, `11/19` draft tokens accepted; nmax2 `2.243` tok/s (`0.848x`), `322.45MB/output` (`1.138x`), `20` target batches, `15/24` accepted. MTP reduces target scan count but verification expert-union bytes increase enough to erase the benefit, matching the external sidecar mechanism. Therefore MTP is not canonical integration now. The separate instrumented quick artifact sha256 `a188e2f33dc050b41c295215fbff76fd045e25ae7d5682045b1d4b79671f2eec` is used only for hit/miss mechanics because byte-level FNV hashing perturbs timing.

Immediate consequence: denseC+split-head remains a byte/package/compute candidate when run without speculation, but the strict speed critical path is expert traffic. New lanes are cache-size/reuse/granularity measurement (speed worker) and router top-k quality frontier (quality worker).


## Decision rules

1. cache1024 is the first reproducible diagnostic because it is the owner-measured working configuration.
2. cache2048/3072 are optional later memory-risk probes only after allocation ledger and successful cache1024 telemetry.
3. Keep only an optimization if it improves accepted output tok/s or memory at fixed quality evidence. Do not count rejected drafts.
4. The next evidence blocker is Windows/RX570 target telemetry from the combined I/O plus allocator ledgers, not another reader or allocator duplicate.
5. Success criteria remain unchanged: 100 accepted tok/s one request, <=2 GiB attributable physical RAM, <=6 GiB model-attributable VRAM, <=2 physical cores, <=1.4e9 B/s physical SSD combined, <=20e9 B package, 128Ki-1Mi context, 10 concurrent, BF16-comparable quality, offline.

## Downloadable denseC joint release published

Release `boom-densec-joint-20261213`: https://github.com/Yahor777/qwen4-boom/releases/tag/boom-densec-joint-20261213

The complete byte-verified denseC+split-head+integrated-MTP GGUF is now downloadable as 13 verified parts plus mmproj and `manifest.json` in schema `qwen4boom.release-manifest.v1`. Remote asset digest verification passed in `DENSEC_JOINT_RELEASE_UPLOAD_VERIFICATION.json` sha256 `74e70f174165b0b9e6634747e833a02b2d0361889613395971aa95fa4e9d88e0`: all 13 parts present, sizes sum exactly `19,200,874,912B`, every part has a GitHub sha256 digest matching the locally hashed upload, mmproj digest matches `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`, and manifest digest matches `15e54802bd01a16a341180ca546536280c017095d7255b8c940f3c90d2b328ac`.

Owner/ChatGPT practical handoff is `OWNER_CHATGPT_DENSEC_HANDOFF_20261213.md` sha256 `a1937dc96eae8f0fb69ee64ed6203f4d2815a05d59d08d3911a22f1eec419c41`; exact runtime profile `runtime/boom_final/ready_profile_densec_joint.json` sha256 `6a6673d502ae3c58636b0be5faade24df6c953d2f7d1bcc8ad203305f5d29219`. Recommended first owner test is nospec denseC vs immutable fallback, cache1024, c512/b2/ub2/q8K/f16V, 800MB/s first and <=1.4GB/s only after successful completion. Do not enable MTP in that first A/B because both external and integrated MTP are measured speed-negative in streamed cache1024 diagnostics.

Runtime build provenance for the recommended exact-Vulkan diagnostic is canonical patch sha256 `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71` plus additive v10 patch sha256 `2c6f0610bc68e81c67653bee5538de1cd47ce540271b1290bb81dad4eac0362f`, tree manifest sha256 `f1247312f324dbf30224bb844cdbd530b7b7abb9151ec1b11e8fac329094cc1d`. v10 is rollup v9 plus Vulkan exact batch-invariance controls. It deliberately excludes resident-blk40/equal-ubatch because first owner evidence is nospec.

## MoE cache byte-reduction review result

Runtime worker artifact `results/boom_final/qsa_packed_1797112337/MOE_CACHE_BYTE_REDUCTION_REVIEW.json` sha256 `9e8f9ba4ac3deb2c...` (manifest authoritative) establishes that cache transfer accounting is already efficient: slots exactly expert-sized, reads coalesced, alignment padding <0.5%, so byte reduction must reduce miss count or payload. At cache1024 there are only about795 expert slots versus up to320 distinct `(layer,expert)` activations/token with no cross-layer dedup; that is only about2.5 tokens of working set. Exact router-ahead cross-layer lookahead is impossible because layer M routing depends on layer M-1 output. CPU-share/pipeline/pinned/parallel are placement/latency-only and do not reduce bytes. Runtime worker is now assigned per-layer hit/miss/bytes instrumentation; quality worker is measuring fixed top-k quality with runtime metadata override where valid.
