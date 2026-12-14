# Qwen4-Boom master handoff — 2026-12-14 sprint

This is the authoritative sprint evidence ledger. Final sprint status: **strict RELEASE_GO is false**. The best practical artifact remains denseC-splithead-noNextn nospec; the best measured single-stream speed mechanism is official reduced-vocab MTP width2 on a fully resident pruned target. Native TableFree REAP128 selection is closed as a structural negative, and all sprint compression axes tested here are closed or dominated. Do not overwrite the immutable fallback or published releases.

Cloud Linux/T4/Vulkan measurements are mechanism diagnostics only. They are not RX570/Windows evidence. All rates below are accepted final output tokens unless explicitly marked draft/rejected. Physical SSD, process reads, RSS/private commit/VmHWM, VRAM, logical bytes and compute are separate quantities.

## 1. Immutable artifacts that must be preserved

| artifact | bytes | sha256 | status |
|---|---:|---|---|
| fallback `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf` | 19,147,716,088 | `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1` | immutable working fallback |
| denseC `Qwen4-Boom-denseC-splithead-noNextn.gguf` | 18,895,140,416 | `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed` | best practical quality-validated artifact |
| q8 mmproj | 614,194,528 | `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21` | vision payload |
| complete denseC text+vision package | 19,509,334,944 | component hashes above | under 20e9 decimal cap |
| v13.1 Windows zip | 22,251,958 | `2666f4f9ff3f011abbf300288ca7793098ae716d920f8fc93a94887116a60916` | immutable release, do not retag |
| v13.3 Windows zip | 22,251,867 | `5a4f13d2cfa5755d1c33b5a3f31a7932dbeaf6b057befc0dc8fc12b26834364a` | prior diagnostic binary |
| v13.4 Windows zip | 22,226,537 | `991411f2d1b7a004ebd6986e5f25f75cb9c6f61123d96e7497d3c61f48942e66` | current diagnostic binary |
| v13.4 inner `llama-server.exe` | see zip | `30728c5ddd7674b7d16a1ff9c933352f8e8bf5acb6f01e79cedd9e8ebf9d803a` | byte-verified CI output |
| v13.4 prebuilt build-info sidecar | 1,984 | `ccbffe31b9c71724c698b49cd971b42de8249bb1caf47d83671f227cbe30db11` | additive release asset enabling `start.ps1` provenance validation |
| denseC-noNextn interactive profile | 4,751 | `99408692daa3b7e02d02e724f23eafc956b978364e6e0432a489724115a4e5f3` | `runtime/boom_final/ready_profile_densec_nonextn.json`, guarded diagnostic launch profile |

## 2. New sprint model/draft artifacts

| artifact | bytes | sha256 | status |
|---|---:|---|---|
| TableFree base `wolle-one-checkpoint-Q3_K_XL.gguf` | 15,521,959,520 | `840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6` | Apache-2.0, quality-validated reproduction base |
| corrected TableFree reproduction asset | release asset | `ee251df4ab1e6ec8dd15f6d3b5f9f5837c4b53f8ca028dff374a36b4d20d478d` | PPL `2.5151±0.083`, vision 6/6 |
| `TableFree-REAP66-noNextn.gguf` | 5,737,056,448 | `661a855598b4135bd009ae67f482b12ae9105bea92efd048e02dd6170ef602e2` | traffic-passing but quality-degenerate |
| `TableFree-REAP128-noNextn.gguf` | 8,801,749,184 | `17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19` | coherent but multilingual/factual-damaged, traffic-failing |
| official reduced-vocab MTP draft `qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf` | 510,283,552 | `83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1` | best measured speculative draft |
| official full-vocab MTP draft `qwen4-mtp-full-q2k-outiq1-embq2k.gguf` | 582,872,832 | `0aeda0320fd21fbb78d370bb890ab52403ba0df430dd36270ef812f2e9865eb0` | retained provenance artifact, not needed because reduced-vocab RU acceptance was strong |
| Sagittarius-A MXFP4 DFlash2 draft | 221,253,280 | `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68` | small DFlash2 diagnostic, superseded by MTP width2 single-stream |
| rank8 fitted adapter f32 | 648,826,336 | `7a5e50c5381b935a5f34e98167df17515a3aa9e30fa53ad5937c0796a931766f` | experimental recovery negative/insufficient |
| rank8 fitted adapter f16 | 324,423,136 | `c480323b11148e0b914becc320783c8eac28d347cff76d6fe633fea26cbcfed9` | experimental recovery negative/insufficient |

REAP128 was uploaded in six verified release parts. Release manifest `manifest-reap128.json` sha256 `23d6770cc72d0b25f709b3e2e1f1d343ee17d54da78ef536f4f039cbc9cc4a09`. Owner reconstruction script: `download_reap128.ps1` sha256 `8784a8c42a90d1dc19d32424f48b2b79fe49904a78986234264b5b5a1b843d0e` at this checkpoint. It downloads six parts, verifies each part hash, concatenates in order, verifies total size/hash, and refuses to overwrite mismatched files.

MTP download script: `download_mtp.ps1` sha256 `fbf8281a805f371a2b8ab5856b054856d0c493fdc233d558c760df9dea49d498`. Corrected MTP manifest r2 asset `qwen4-mtp-width2-diagnostic-manifest-r2.json` sha256 `796ca90f820b6685f2a561bbc85aad0d8583179be031d0ecc5a48bbea7fb7cd8`; r1 is superseded because it mislabeled decimal GB as GiB.

Owner A/B comparator: `runtime/boom_final/tools/compare_server_benchmark_ab.py` sha256 `70853e9d4569b12b3edc4a94587d92c629953104011bbda5b8ba7c06ec7105d5`; it matches task/repeat rows, requires exact content hashes, and computes accepted-decode plus process/physical bytes-per-output ratios without counting draft tokens.

## 3. Runtime provenance

- pinned llama.cpp: `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
- canonical patch sha256 `783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71`
- canonical tree manifest sha256 `61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9`
- v13.4 additional rollup patch sha256 `f232f697561eab2f94d77c2c5983e7fc70e742335fee02a689ab053fc146ad37`
- v13.4 final tree manifest sha256 `3c540ee6b781ebc0534b4b38fcfaadd75b42310abc3658bec1fcc430fe94b568`
- CI run `49280922182`, canonical_ref `0ebb1abd`, 17 binaries byte-verified
- grouped mode opt-in: `GGML_VK_BATCH_INVARIANT_MM=1` plus `GGML_VK_BATCH_INVARIANT_MM_GROUPED=1`; omitting grouped preserves v13.3-like serialized behavior

Measured exactness environment:

```text
GGML_VK_BATCH_INVARIANT_MM=1
GGML_VK_FORCE_MUL_MAT_VEC_ID=1
GGML_VK_FA_FIXED_SPLIT_K=4
LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1
LLAMA_SERVER_SPEC_ADAPTIVE=0
```

Grouped v13.4 passed denseC RU exactness, resident batch shapes b8/b32, repeated long prompts, seed2000 controls and bounded sampling smoke. It remains experimental because all execution evidence is T4/Vulkan, not RX570.

## 4. Exact prompts used by the resident speculative probes

The speedworker MTP/DFlash2 harness uses these exact `/completion` prompts, temperature 0 unless otherwise stated:

```text
math: What is 17 times 23? Answer with only the final number.
code: Write Python code for a function that returns the nth Fibonacci number.
ru: Ответь по-русски: чем перплексия отличается от точности?
en: Explain memory bandwidth in one paragraph.
```

The owner-facing Windows server harness uses these fixed chat prompts:

```text
code_python: Write a complete Python program that parses a small arithmetic expression language, evaluates it, and includes concise comments explaining the parser. Continue until the implementation is complete.
russian_explanation: Подробно объясни на русском языке, как работает спекулятивное декодирование в больших языковых моделях, какие ошибки методологии измерения встречаются и как проверить реальное ускорение. Напиши развернутый технический ответ.
math_reasoning: Solve and explain step by step: a storage system reads expert weights from SSD while a model generates tokens. Derive a simple performance model, give numerical examples, and discuss cache misses, bandwidth and latency. Be detailed.
```

Raw machine-readable evidence is in `results/boom_final/resident_speculative_final/RESIDENT_DFLASH2_AUDIT.json` and worker branch artifacts. Do not infer output quality from draft acceptance alone; exact output means target-verified final token IDs matching nospec greedy controls.

## 5. Exact public-source audit ledger

| source | exact revision/commit | license | relevant finding |
|---|---|---|---|
| `https://huggingface.co/Qwen/Qwen4-35B-A3B` | current `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`Update MTP weights (1207)`), prior `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` | Apache-2.0 | MTP sparse extraction manifest confirms conversion is post-update; sparse safetensors sha256 `c5293abf626717d339c4fb8b507f1737485cc29edca571b91a0a874c4405ae9b` |
| `https://github.com/Betelgeuse-AI/Betelgeuse/releases/tag/v0.10.0` | `c4a4d2fb0e77171046e83e90717ae90d179ae30a` | MIT | batched DFlash2 implementation uses attention-mixed `cur` feature taps, rollback/verification, adaptive behavior, CUDA kernels; RTX/CUDA results not portable to RX570 |
| `https://huggingface.co/Betelgeuse-AI/sagittarius-a` | `94f939c574afbe8c33aee717997969d8315371c0` | Apache-2.0 | small MXFP4 DFlash2 draft; exact single-stream speed positive but not best and concurrency mechanism fails |
| `https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF` (the current destination for the gr0010 TableFree lineage) | GGUF revision `eb9b58ebcd470dff29609f9ceb03e8318c58e40d`; base repo metadata `da45ea60c49a25fa8c31a6642eba17f201ae9544` | Apache-2.0 | complete package `16,424,781,632B`; quality reproduction passes small screens, but owner-shape traffic is catastrophic and not a denseC replacement |
| `https://huggingface.co/anik-jha/Qwen4-35B-A3B-10GB-GGUF` | `0a46d34cc304f70bb6bd837fa38135f3e6c6749a` | Apache-2.0 | strict package fails: text+required table+adapter already `20,359,947,264B`, over the cap even before vision; recovery evidence coding-only, broad/multilingual/vision quality unvalidated |
| `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `5ad37d0645bfce69cab202c1077fad1243e25bed` | Apache-2.0 | smallest body+Q8 table+BF16 mmproj about `36.05e9B`; no strict fit without independently validated PLE compression |
| `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | Apache-2.0 | BF16 block drafter, 395M params; BF16 memory/compute too costly, no strict evidence |
| `https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2` | `bea668255ea067f610a8a9325f9b6b2b7e9e2f24` | Apache-2.0 | on-policy continued training claims did not improve measured denseC acceptance materially even at width7; permanently closed for sprint |
| `https://huggingface.co/OrbitLabsCo/Qwen4-35B-A3B-DFlash2` | `8aa791792642010f3a70596a1148d280b8d92dd8` | Apache-2.0 | long-context fine-tune documentation only; no strict evidence |
| NInfer Qwen4 docs | iosub `09bb76d0d297c404f89153343d2f8ef23be230c0`, iamwavecut `63d1f4663f9b312be9ac597c7a7a0cc130f316ec` | Apache-2.0 | RTX3090/5090/CUDA evidence, large host/PCIe environment; confirms mechanisms but no RX570/Vulkan/2GiB solution |
| QEngine Qwen4 docs | `df5f18d2f4c32adc73c4c0790882c4b6ea7a4cf5` | MIT | small-VRAM mode disables DFlash2 due expert union traffic; disk tier 16GB RAM still only ~38tok/s on RTX3090/NVMe, so not strict |
| host-RAM QSA KV branch | `0d2bdfa1703a9b2302780a145674d9271f2c4757` | MIT | long-context host KV costs ~5.43GiB RssAnon at 512K q8/q4; impossible under 2GiB strict RAM |
| Strata issue9394 | issue text sha256 `8c9e62a7c7406bd7ece9eafeaacf6118bf60b0abb47dc908b405c70156543699` | n/a | RTX3060/CUDA13/32GB RAM tuning evidence, not strict or RX570; MTP regressed in their cache-starved setup |
| MoE-CORE/MoE-Infinity | arXiv HTML sha256 `6e44a582870fb97bdb7b356095028ba839675d7ebeb58e0a63731a01a23b5f7a`, repo `a306c25df26f0669d3d3636cf1e417e48bf057c1` | Apache-2.0 | conceptually relevant, but CUDA/PyTorch/high-memory and no Qwen4 strict implementation |
| k2quant | `0f8e57b118da31754c337f07aef5d4fcd47bf5bf` | MIT | no direct Qwen4 RX570/Vulkan implementation |
| BasinKV | `f5262a7d978e392f50db947af8769dd1ac7e10c1` | Apache-2.0 | host/SSD KV research requires CUDA/HIP/host RAM, not strict sprint integration |
| PolyStrata | `c0c115348faa8c2aeafbe5d6748d58d603bb1df3` | MIT | HIP/CUDA/host-memory throughput claims do not transfer to RX570 strict gates |

Audit artifact bundle sha256 `7eece7876d349862d0acf1de9617f19191ff8f9e447345555c999e0928029ab2`. No unreviewed publisher scripts were executed.

## 6. Hypotheses, experiments and outcomes

### A. DFlash2 small-draft hypothesis

Hypothesis: a small trained block drafter can increase accepted-token throughput while exact target verification preserves output.

Results:

- Sagittarius MXFP4 width4 resident REAP66 grouped: exact 8/8, warm `36.96` vs `28.54` accepted tok/s nospec (+29.5%), warm reads 0, VRAM `5419MiB`, VmHWM `1,748,533,248B` (`~1.628GiB`); probe sha256 `fc641e3101e2ce1ce20eb14e46ec8e1f8b57b642dbf098fcc10febf17b82da94`.
- denseC width4 exact but often speed/byte-negative. Cloud denseC control about `7.90` vs `6.73` tok/s (+17.4%) in one configuration, but process-read traffic worsened from ~90.8 to ~110.6MB/output. RU neutral/negative.
- width7 and BF16 helper are closed. OceanZ width7 exact but strongly speed-negative; RU acceptance `26/136`, EN `28/116` and no rescue.
- DFlash2 true 10-way continuous batching collapses mechanistically. With `pmin0`, full-width drafts are still generated, but truly concurrent acceptance is 0-1 token (~0-0.9%); exactness 10/10 only because target verification protects outputs. Concurrent wall `34.50s` vs `12.65s` nospec; probe `dbd0be81dc96f6c1b98533f57fb1142a7376346fd6666187748ad8066c09790c`.

Conclusion: exact-output drafting works mechanically single-stream, but DFlash2 is not a concurrency accelerator in current llama.cpp-style implementation and is no longer the best single-stream candidate.

### B. Official MTP hypothesis

Hypothesis: official post-Dec7/Dec8 MTP weights may have better calibrated single-stream acceptance and be multi-seq-aware.

Results:

- width1 resident REAP66: exact 8/8, warm `33.68` vs `28.53` (+18.1%); math42/53, code42/52, RU39/55, EN41/54; VRAM5507MiB, VmHWM ~1.7GiB class; probe `a1696856c91742218916a6c6fb16e667c27dcb670a1f6a54f4ab2efdb847c14b`.
- width2 resident REAP66: exact 8/8, warm `37.70` vs `27.79` (+35.7%); math `36.79`, code `39.54`, RU `35.50`, EN `38.98`; warm reads 0; VRAM `5509MiB`, VmHWM `1,864,704,000B` (`1.737GiB`); probe `67ee2a6dc07b18db2ee6312673b9f5dcf51a0738a4fa9207329072f7f6a8b6d4`.
- validation batch shapes exact 2/2 at b8/b32; repeated long prompt exact 2/2; seed2000 exact 4/4; actual ctx131072 exact 1/1 but VRAM `8903MiB` width2 vs `8183MiB` nospec.
- width1 concurrency exact 10/10 and drafts mechanically function under multi-seq batching (~9-15 accepted of 16-22 generated/request), but wall `23.86s` vs `12.58s` nospec; per-request mean 1.94 accepted tok/s not summed; VRAM6202MiB, VmHWM3.96GB; probe `80e68c3deef16ce2540bec3ede67b62b576fe176f0eb7876355c1220ef6bf22f`.

Conclusion: official reduced-vocab MTP width2 is the best measured single-stream speculative diagnostic only when the target expert working set is fully resident. Width sweep closed at 2. It does not solve concurrency, true-context memory, or target quality.

For cache-incomplete foreign REAP128 the same mechanism is rejected: exact 8/8 but warm repeat `13.52` vs `14.33` accepted tok/s nospec (-5.6%); process/disk reads worsen to `30.60` vs `24.71MB`/accepted warm and `33.92` vs `29.15MB` first-pass, far above the strict 14MB budget. Summed measured reads also increased. Probe sha256 `979494ec70ecd0e5f1d5ebdc1e8ce5e3c56b92ae3ae567fcea2a6b77353c0218`. Ledger caveat: per-arm GGUF ledger is invalid for the external-draft arm because loading the draft resets/overwrites the global ledger; row-level process/disk counters are primary evidence.

### C. Pruned target quality/recovery hypothesis

Hypothesis: removing low-salience experts can solve SSD traffic while preserving enough quality after adaptation.

Results:

- REAP66 traffic: cold decode `4.151tok/s`, read `1.514MB`/accepted; warm decode `3.828tok/s`, read `0.0MB`/accepted; VmHWM4470MB, VRAM2837MiB.
- REAP66 quality: PPL `4.8213` vs target `2.5151`/fallback `2.5198`; generation degenerate.
- fitted rank8 adapter scale curve: `0.0→4.8213`, `0.1→4.4824`, `0.25→4.3646` optimum, `0.5→4.3946`, `0.75→4.4870`, `1.0→4.6946`, `2.0→9.8231`. Generation still loops. Adapter explains only about 23% of MoE error; direction/base mismatch dominates. The adapter cannot even be evaluated on REAP128 because its 66-expert tensor shapes are incompatible and llama-cli segfaults rather than transferring.
- foreign REAP128 artifact: PPL `3.7598`; coherent math/code/json but multilingual/factual failures. Traffic cold `79.6MB`/accepted, warm `33.3` then `22.6MB`/accepted, warm decode up to `13.76tok/s` in 4GiB cgroup shape.
- foreign-vs-native top128 overlap only ~75%; this initially suggested base mismatch between foreign REAP selection and distilled TableFree.
- native ranking at 4.6k tokens/layer was unstable: split-half Spearman mean `0.667` (min `0.49`), top128 half-overlap ~76%.
- expanded native capture/scoring at 16,384 tokens/layer (3.6x data, six-domain document-disjoint train, prompt-only ctx512) did not improve stability: Spearman mean `0.662` (min `0.502`), top128 half-overlap `75.3%` (mean `96.4/128`, min `86`). This data-scale invariance is decisive for the predeclared top128 guard: expert importance is highly diffuse and context-dependent rather than merely under-sampled. No high-confidence fixed top128/256 subset exists under that guard, so no native artifact was built. This does not mathematically rule out every possible pruning method, but rank-based REAP expert-count reduction is a structurally fragile compression axis for this model family at either foreign or native selection quality.

Consequence: the measured quality/traffic joint problem is unsolved by every compression axis tested in this sprint. Final axis map: (1) rank-based expert-count reduction is structurally fragile; (2) 2-bit requantization is strictly dominated; (3) recovery adapters are real but insufficient in magnitude and do not transfer mechanically across expert counts; (4) traffic solutions exist only where quality dies (REAP66). Plausible future directions are recovery training at scale or higher-bit structured expert-output compression with custom kernels, not 2-bit requantization or rank-based pruning alone.


### Long-context KV arithmetic independent of implementation

Qwen4 has 10 full-attention layers in 40 text blocks (`full_attention_interval=4`), with `num_key_value_heads=2` and `head_dim=256`. For one token in one full-attention layer there are `2*256=512` K values and 512 V values. Approximate cache bytes per token across all 10 full layers:

| cache format | bytes/token, 10 full layers | ctx131072 KV | ctx1048576 KV |
|---|---:|---:|---:|
| q8_0 K + f16 V, current measured shape | ~15,680 | ~1,960MiB | ~15.31GiB |
| q8_0 K + q8_0 V | ~10,880 | ~1,360MiB | ~10.63GiB |
| idealized 4-bit K+V without overhead | ~5,120 | ~640MiB | ~5.00GiB |
| estimated 4-bit K+V with scale metadata | ~5,760 | ~720MiB | ~5.63GiB |

This arithmetic is not a promise that 4-bit/FWHT preserves BF16-like quality. It establishes two constraints: (1) even ideal 4-bit exact-per-token KV for 1M is about5GiB before nonexpert weights, routed expert weights, linear-attention state, indexer state, compute buffers and fragmentation, so the simultaneous <=6GiB VRAM plus <=2GiB RAM gates leave no realistic room for a BF16-like quality-preserving resident implementation — moving KV from VRAM to host RAM does not create memory, it only moves the same attributable bytes; and (2) at128K, 4-bit class compression is necessary but not sufficient because the measured compact REAP66 process already uses `8183MiB` VRAM nospec before concurrency.

### D. Context-memory compression hypothesis

FWHT4 attention K/V compression e2e at ctx4096:

- base PPL `7.2297`
- fwht4 `7.2363` (+0.09%)
- joint fwht4+indexer-q8 `7.3187`

Conclusion: fwht4 compounding-neutral is confirmed at tested scale; indexer q8 is approximately safe but not neutral (~1% class cost in longest chunk). This is future context-memory work, not sprint integration. Validation artifact sha256 `6723c9291840eee26c65e19ccee6d98518da3f70ea56576cf52401865e2f0509`; runtime lane deliverable sha256 `d62254e2bd7fd6b320d046e00a0aa4f06740ab5899fe4979527b6ca9542faa97`.

### E. Output split-head / vocabulary output economics

The output split-head surgery path was evaluated and rejected for sprint integration: expected savings were only about 228MB for denseC, all rows still compute, so it does not materially reduce per-token FLOPs or critical SSD traffic. It remains useful for package-size engineering but is not a 100tok/s mechanism.

### F. Public 80-200tok/s transfer hypothesis

Hypothesis: public host-RAM/CUDA systems might transfer directly to RX570/Vulkan.

Conclusion: rejected. Their measured performance relies on CUDA/HIP, larger VRAM or 32-64GB host RAM, fast PCIe/NVMe, and sometimes mmap/host KV. Those measurements are useful design evidence but not strict owner evidence. The strict 2GiB RAM and 14MB/accepted SSD constraints remain central.

## 7. Current truthful gate assessment

| gate | current assessment |
|---|---|
| package <=20e9B incl vision | PASS denseC `19,509,334,944B`; smaller REAP artifacts also pass |
| 100 accepted tok/s single request | FAIL; best quality-valid owner shape remains single-digit, best degenerate-target T4 diagnostic `37.70tok/s` |
| <=6GiB model VRAM | possible in short-context resident shapes around5.5GiB, but actual ctx131072 measured `8183-8903MiB`, so long-context strict FAIL |
| <=2GiB attributable RAM | single-stream width2 diagnostic `1.737GiB` VmHWM passes/near passes. Ten-way memory is workload-history dependent: dedicated composition probe `2.105GB` decimal nospec (`1.960GiB`) / `2.573GB` decimal MTP (`2.397GiB`); prior realistic harnesses reached `3.443-3.96GB` decimal. FAIL for MTP/realistic workload histories |
| SSD <=14MB/accepted | denseC fails badly; foreign REAP128 nospec warm roughly `21-33MB` depending control fails; cache-incomplete MTP width2 rows `17.49-40.89MB` (mean `30.60MB`) also fail; only REAP66 warm passes but quality fails |
| 2 physical CPU cores | harness convention logical `0,1,2,3`; no separate violation identified |
| 128K-1M true context | FAIL memory; no measured practical path under caps |
| 10 independent concurrent requests | exactness can be maintained, but memory fails and speculative verification is speed-negative compute-bound |
| BF16-like quality | denseC practical smoke passes but formal BF16 parity not proven; REAP66 fail; foreign REAP128 damaged |
| offline | PASS |
| vision | real mtmd smoke exists for denseC/TableFree family; owner RX570 validation remains required |

## 8. What not to rerun

Closed as duplicate/negative for this sprint:

- width3+ official MTP
- width7 DFlash2
- BF16 Radix/anik DFlash2 helper
- OceanZ width4/width7
- ponzles Q2_KX speculative draft
- DFlash2 as concurrency solution
- generic FWHT integration before a quality-valid target exists
- output split-head as a speed mechanism
- cloud/RTX throughput substitution for RX570 evidence

## 9. Open items at the time of writing

1. Native REAP128 top128 selection is closed as a structural negative under the predeclared stability guard; do not build a native top128 artifact.
2. Foreign REAP128 + official MTP width2 is measured and rejected because speculation increases expert-union traffic under partial cache residency without robust speed gain.
3. Adapter transfer to foreign REAP128 is closed mechanically negative: the fitted adapter is shaped for 66-expert tensors and segfaults on the 128-expert base, so no transfer is possible without retraining. Vision on foreign REAP128 with BF16 mmproj passed 4/5 literal bounded cases (red/blue/cat/circle correct); the digit7 “failure” answered `Seven` instead of literal `7`, so it is a harness-format false negative rather than proven vision damage. Vision therefore looks mostly intact in this tiny smoke, but the sample is too small for a quality claim. The Q2_K foreign-REAP128 frontier is also closed. Stock `llama-quantize --allow-requantize` produced `TableFree-REAP128-noNextn-Q2_K.gguf`, `7,275,770,048B`, sha256 `4a819057f3284e1832c5557af9933f28acb2bda5e08c176109d91d6988c9cb21` (ratio `0.827` vs Q3 input). It is explicitly a pessimistic Q3→Q2 requant lower bound, not native Q2 from full precision. PPL worsened to `5.2795` vs `3.7598` for REAP128-Q3 and `4.8213` for REAP66-Q3, while remaining byte-larger than REAP66. Generation was still surprisingly coherent, but the point is strictly dominated and 2-bit expert-output quantization is closed for quality-first use. Artifact evidence sha256 `b81cab7d3981771443fbaed83b46243162cdac009570d3af71c14ff6b1ca403a`.
4. Final owner handoff must update any stale hashes and incorporate these final controls.

## 10. Coordination/provenance

- coordinator branch: `devin/boom-final-integration-b65086`, PR65
- speedworker final audit commit initially `a22740d1`, followup MTP validation `6ba22489`, memory composition followup `6c42aee4`
- runtime lane PR67 commit `fa542419` carries FWHT validation; copied validation artifacts are in PR65
- quality lane supplies REAP66/REAP128/adapter artifacts and native-selection evidence
- do not merge to main, force-push, use paid resources, create extra sessions, or run owner-machine commands without owner execution
