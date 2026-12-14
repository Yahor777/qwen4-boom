# Resident-regime DFlash2 / MTP / external radical-throughput audit — MEASURED, STRICT FAIL

Date: 2026-12-14. Hardware: cloud Linux Tesla T4 + Vulkan diagnostic only. **Not RX570 evidence** and not strict-release evidence. Accepted output means final completion tokens only; rejected draft tokens are never counted.

## Decision inputs already measured

### REAP66 + Sagittarius v13.2 mechanical matrix

Inputs:

- target `/home/ubuntu/sprint-speed-audit/resident-reap66/TableFree-REAP66-noNextn.gguf`, 5,737,056,448 B, sha256 `661a855598b4135bd009ae67f482b12ae9105bea92efd048e02dd6170ef602e2`
- draft `Betelgeuse-AI/sagittarius-a` revision `94f939c574afbe8c33aee717997969d8315371c0`, Apache-2.0, `Qwen4-35B-A3B-DFlash2-MXFP4.gguf`, 221,253,280 B, sha256 `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`
- v13.2 attention-mixed tap patch sha256 `00981cd7025d63e2f188c25f65292ddf7272b1983c7311651679a51dc6c7d676`, coordinator commit `6017923c5f8253c5fb9d5a8369898c0764987ab1`
- runtime command shape: `-c1024 -b16 -ub16 -t2 -ngl all -cmoe --moe-cache-mib 3328 --spec-type draft-dflash2`; width4/width7; exact batch-invariant Vulkan controls enabled

Results, warm repeats only (`repeat>0`), three domains math/code/en, 48 output tokens/request:

| arm | exact greedy IDs | accepted decode tok/s mean | end-to-end tok/s mean | warm process-read bytes/output | acceptance length incl target | draft acceptance | max RSS | max process VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nospec | reference | 24.41 | 20.30 | 0 | - | - | 1.26 GB | 5164 MiB |
| width4 | 9/9 exact | 24.47 | 20.21 | 0 | 1.80 | 52.2% | 1.44 GB | 5399 MiB |
| width7 | 9/9 exact | 20.95 | 17.71 | 0 | 2.21 | 38.4% | 1.49 GB | 5408 MiB |

Cold first-pass reads are large (mean about 16.6 MB/output across the first math/code/en requests), then fall to zero after the small resident expert set is warm. This confirms the regime change mechanically: expert-union SSD misses are no longer the dominating term. However width4 is only mean-neutral and width7 is negative on the degenerate REAP66 target. Domain split: width4 helps code (about 28.3 vs 24.1 tok/s warm) but is neutral/negative on math/prose. This is **non-quality mechanical evidence** because REAP66 recovery training is separate.

Diagnostic default-batching control (`--no-exact-controls`): width4 still matched nospec greedy IDs 6/6 in the same bounded math/code/en x2 probe, but this is not exactness proof. Warm speed improved materially: 33.77 vs 24.55 accepted decode tok/s (+37.6%), zero warm process-read bytes, VmHWM1.48GB, process VRAM5420MiB. This indicates that conservative exact batch-invariant serialization costs about 38% of resident width4 throughput. It is a strong motivation for broader exactness validation or a purpose-built exact width-aware kernel, not an integration decision.

Expanded bounded validation, still degenerate REAP66/T4/default batching:

| control | exact greedy IDs | width4 vs nospec accepted decode tok/s | notes |
|---|---:|---:|---|
| core n96, math/code/RU/EN x2, b16 | 8/8 | 36.03 vs 27.23 (+32.3%) | RU nearly neutral (~28.0 vs 27.4), acceptance low |
| seed2000, all domains x1, b16 | 4/4 | 23.68 vs 21.37 (+10.8%) | cold/single-repeat mean, RU negative |
| b8/ub8, math/code x1 | 2/2 | 21.47 vs 18.39 (+16.7%) | cross-shape tokens match b16 |
| b32/ub32, math/code x1 | 2/2 | 22.09 vs 18.82 (+17.3%) | cross-shape tokens match b16 |
| repeated long prompt 1343-1727 tokens, ctx4096 | 2/2 | 47.55 vs 24.87 (+91.2%) | ideal repeated-context case, acceptance 100%, not generalizable |

Cross-batch comparison: nospec and width4 greedy token IDs were identical across b8/b16/b32 for math/code in this bounded test. This is meaningful batch-shape evidence but still not proof across long natural context, sampling distributions, all batch sizes, RX570, or a nondegenerate recovered target.

Grouped exact v13.4 core result: width4 matched nospec greedy IDs 8/8 across math/code/RU/EN x2. Warm mean speed was 36.96 vs 28.54 accepted decode tok/s (+29.5%), with math36.98 vs28.76, code41.28 vs28.48, RU28.47 vs28.47, EN41.09 vs28.43. Warm process/disk read bytes were zero. VmHWM1.75GB, process VRAM5419MiB at ctx1024. Probe sha256 `fc641e3101e2ce1ce20eb14e46ec8e1f8b57b642dbf098fcc10febf17b82da94`. This is the first exact resident-regime result that preserves most of the width4 upside, but it remains degenerate-target/T4 diagnostic evidence.

Grouped batch-shape controls also passed the within-arm nospec comparison: b8 math/code exact2/2 (width4 16.84/26.45 vs nospec14.83/20.53 tok/s; probe sha256 `7480b3c322928a0fef7d557158827a7dc824f8966c62d102a3843c7deed1a713`) and b32 math/code exact2/2 (16.60/26.48 vs15.74/21.14; sha256 `fb7ce04d67d20a2fa0ccf85d0d12d999b48119de435fb0a8e9edc366df1b043d`). These are cold/single-repeat speed rows, useful mainly for exactness and sign rather than steady-state magnitude.

Width7 grouped resident control matched greedy IDs 8/8 but was worse than width4: mean32.11 vs28.81 accepted tok/s (+11.5%) and math/code/EN below their width4 values, with RU21.44 vs28.44 severe regression. Fixed width7 is rejected even though it exercises the full trained 8-position verification block. Probe sha256 `b36bab30249689f486c8369ad4ec007d4b3df5313a0fc224d6108e53312c7a88`.

Actual ctx131072 memory smoke also passed one exact control but measured process VRAM 8183MiB nospec and 8445MiB width4. Thus even the compact resident REAP66 target fails the strict <=6GiB model-VRAM gate at true128K before considering ten concurrent requests. Probe sha256 `be77837f3567a1b747fbb0e6e56c6d0deccd19652c34a9925107fbdbb09d8965`; this is a memory smoke, not a long-context quality or steady-state speed measurement.

Adaptive grouped resident control (`LLAMA_SERVER_SPEC_ADAPTIVE=1`, max width4) also matched greedy IDs 8/8. Mean speed was 36.12 vs28.67 accepted tok/s (+26.0%), slightly below fixed width4 on this degenerate target but with fewer low-value drafts; RU remains neutral. Probe sha256 `404d1786a895e490bea2cf46354ec6e5aa15d67e12642450196f7cb16695a612`. Grouped cross-batch comparison also matched first-48 greedy IDs across b8/b16/b32 for math/code in both nospec and width4.

Grouped repeated-long-prompt control also passed exactness 2/2. Width4 reached 48.17/50.62 vs nospec26.08/27.09 accepted tok/s for math/code with 1343-1727 prompt tokens and ctx4096. This is an ideal repeated-context/degenerate-target case with 100% draft acceptance, so it demonstrates maximum mechanism upside, not general long-context performance. Probe sha256 `529314fbc280d3a2c2d804ebeccde8ed65c66962b4b7270af5d986a0439169d3`.

Resource scaling control at ctx16384 (n_predict8 smoke only): nospec process VRAM 5516MiB, width4 5760MiB. Compared with ctx1024 values around 5167/5424MiB, allocation scales at roughly 22MiB per 1K context in this runtime. Linear extrapolation to 128K is about 8GB and therefore already exceeds the strict <=6GiB model-VRAM gate before proving populated long-context quality, concurrency, or owner performance. This extrapolation is diagnostic, not a substitute for a real 128K measurement.

Negative control before v13.2: the same mechanism with the wrong `hc_stream_mean` tap had 1/15 accepted drafts (mean len 1.20) and exact output but much slower decode. It is not evidence against DFlash2. The corrected attention-mixed `cur` tap is required. Coordinator's independent CPU positive control: 25/37 accepted (67.6%) at nmax7.

### Ponzles Q2_KX secondary smoke

Ponzles Q2_KX loads in canonical v13.2/Vulkan and matched nospec on a single 8-token math smoke, but width4 acceptance was only 3/11 and speed was lower (6.58 vs 9.82 tok/s cold tiny smoke). This is not a speed decision, only a compatibility note. Sagittarius remains primary because it is the draft family behind Betelgeuse's published acceptance and Q2 saves only about 56 MiB.

### denseC v13.3 bounded control

The denseC blocker was fixed by coordinator v13.3 splithead support (`output_hi`/`output_lo` + row concat). Patch sha256 `feb762549858496934bd29cf65c24088c9ea5f17148850e8b63624685040ef42`; built `libllama.so.1` sha256 `904fa1e4a63b56ada18a03e59aa7a2746dba52557480d193964951ca438fe914`.

Bounded matrix used denseC-noNextn (18,895,140,416 B, sha256 `2ca8a3056541c30efaf3bc8089b895c48b25a59f90cd842f761c71e8ce9d01ed`), Sagittarius MXFP4, cache3584, `-c1024 -b16 -ub16 -t2`, math/code/en x2. Exact greedy IDs matched nospec 6/6 for both widths. Unlike REAP66, denseC is a streaming/nonresident target, so expert-union traffic matters.

| arm | exact greedy IDs | accepted decode tok/s mean | end-to-end tok/s mean | process-read MB/output | acceptance length incl target | draft acceptance | VmHWM | max process VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nospec | reference | 6.73 | 5.29 | 90.77 | - | - | 1.43 GB | 5142 MiB |
| width4 | 6/6 exact | 7.90 (+17.4%) | 6.10 | 110.62 (+21.9%) | 1.85 | 54.9% | 1.67 GB | 5392 MiB |
| width7 | 6/6 exact | 6.38 (-5.1%) | 5.11 | 135.41 (+49.2%) | 2.02 | 36.3% | 1.76 GB | 5404 MiB |

Width4 is domain-dependent: code reaches about 9.3-9.9 tok/s versus 7.1-7.2 nospec, while math/prose are roughly neutral. The read-bandwidth demand ratio versus nospec is about 1.43x for width4 and about 1.42x for width7, because output speed and bytes/output multiply. Thus denseC width4 is an uncapped-T4 speed improvement but is not strict-viable and is not a safe owner-bandwidth-capped improvement. Width7 is speed-negative. The exactness result is nevertheless important: splithead DFlash2 is mechanically correct and does not corrupt target outputs in this bounded probe.

Additional multilingual exactness result: a default-batching denseC RU/EN width4 control did **not** preserve greedy IDs on RU (`False, True, False, True` in row order RU0/EN0/RU1/EN1), while EN matched. The same RU/EN control with exact batch-invariant controls matched 4/4. Therefore default batching is demonstrably not exact on realistic denseC text and cannot be integrated as exact; the conservative exact-control path is currently required. This also means the REAP66 exact matches under default batching are weak evidence because that target is degenerate/repetitive.

Exact-control RU/EN width4 speed is domain-dependent and not universally positive: RU warm repeats were 7.48 vs 9.88 accepted tok/s (-24%), EN about 8.36 vs 8.54 (-2%), while the earlier exact-control matrix showed code +30.6%, math +13.4%, EN +1.9% on warm repeats. RU acceptance was only 24/89 drafted tokens (~27%). The probe harness explicitly sets `LLAMA_SERVER_SPEC_ADAPTIVE=0`, so these are fixed-width controls. Canonical server does have adaptive width enabled by default unless that env is set to 0, but adaptive recovery has not yet been measured. Fixed denseC width4 is therefore not a universal integration candidate even before byte cost.

Grouped batch-invariant Vulkan gate: coordinator v13.4 opt-in (`GGML_VK_BATCH_INVARIANT_MM=1` plus `GGML_VK_BATCH_INVARIANT_MM_GROUPED=1`) matched denseC RU nospec greedy IDs 2/2 in fixed width4 n48 controls. Probe sha256 `10aed0809a71e296914fdbe174b2d70a432b034ba08bba2c612abd14bb033899`. This passes the critical exactness gate that default batching failed. It does not make denseC RU fast: warm repeat 8.22 vs 10.06 accepted tok/s and 75.9 vs47.9MB/process-read per output.

Adaptive-enabled exact control (`LLAMA_SERVER_SPEC_ADAPTIVE=1`, max width4) matched greedy IDs 4/4. It reduced drafted tokens (RU54 vs fixed89; EN48 vs fixed68) and improved speed, but did not fully recover RU: RU 7.92 vs 9.30 accepted tok/s (-14.8%), EN 8.98 vs 8.46 (+6.1%). Bytes remained adverse: RU82.1 vs59.5MB/output, EN79.1 vs62.3. Adaptive width is therefore necessary for practical use but does not make denseC universal or strict-viable. Probe sha256 `a77d97888f88ea05b258b81bb9c3e067a03b1d9ad54d1c8602571fc4ca193f2c`.

Ponzles Q2_KX same-shape width4 control: exact 6/6 but mean speed neutral/negative (6.64 vs 6.68 nospec tok/s), acceptance 48.1%, AL1.65, 114.0 MB/output. Sagittarius width4 remains clearly better (54.9%, AL1.85, 7.90 tok/s, 110.6 MB/output). Draft size/backend is not the dominant limiter; acceptance quality dominates. The canonical Vulkan tree already contains MXFP4 matvec/mmq kernels, so `unknown type mxfp4` is primarily a loader ftype-label warning rather than proof of missing Vulkan backend support.

DenseC default-batching diagnostic (`--no-exact-controls`) also matched greedy IDs 6/6. It gave 8.33 vs 7.44 tok/s (+11.9%) but 109.9 vs 90.9 MB/output (+20.9%). This strengthens the bounded exactness evidence on nondegenerate text, while confirming that denseC remains SSD/expert-union dominated and is not the resident-regime speed candidate.

## Sampling-distribution audit

Canonical v13.3 contains two distinct verification paths. For temperature >0, DFlash2 can use `--spec-draft-sampling probabilistic`: the draft samples a selector path, records q for every drafted token, and `common_sampler_sample_and_accept_n_rejection` accepts with `min(1,p/q)` or resamples from normalized positive residual `p-q`. That is the standard exact rejection-sampling construction for a proposal distribution q, so it preserves the target distribution mathematically if the target logits/probabilities are exact and q is recorded correctly. If q is absent, the server falls back to sample-and-match; for deterministic greedy drafts this also has exact marginal target-token probabilities because the first output token is always the target sample, while acceptance only controls whether later drafted positions may continue. A finite stochastic test cannot prove distribution equality, but the existing `test-speculative-rejection-sampling` executable was built and run on a generated tiny llama target for 5000 randomized proposal distributions q. Every token was within the 6-standard-error tolerance and the test printed `All tests passed` (log sha256 `d6c43190b807afab041855ac0796e19b2ebcfde8c48f1547a645aa4adc34aa52`, generated model sha256 `e45b416667d1da019071b1df6cb1f5efb3cc5d8d1713e8bd088a4ee060fd0be6`). This validates the verifier construction, not the Qwen4 numeric path. The remaining strict risk is numerical batch non-invariance of target logits; therefore sampling validation must use the same exact batch-invariant controls as greedy. A REAP66 DFlash2 probabilistic-selector smoke at temperature1.0/top_k40/top_p0.95 also loaded, generated, and produced nonzero acceptance without crashing (probe sha256 `23e8a1b02896eb1b411f4ec0cfb1afc8f9d1eb942d73e4a529c9a24a72ef40c8`); per-seed token mismatch is expected because draft RNG consumption changes the coupled stream, so this is operational evidence only. Source hashes at audit time: `common/sampling.cpp` sha256 `7d0a3f2d8573ac73dcb7972c03724602b6f0b8c5ee72d96f537ed3b5588cc251`, `common/speculative.cpp` sha256 `c239e1cd2154c404ebebef13b0a0b65eaf358cb47812ac1aefe87ccad71600dd`, `tools/server/server-context.cpp` sha256 `1f11b46a664052ddffffb7271b1bb3105d37633ac0bbbf653fa015664c6d7ff3`.

## External source audit

### Betelgeuse v0.10.0

Source: <https://github.com/Betelgeuse-AI/Betelgeuse/releases/tag/v0.10.0>, commit `c4a4d2fb0e77171046e83e90717ae90d179ae30a`, MIT license sha256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.

Key verified facts:

- Release assets include `betelgeuse-0.10.0-linux-x86_64-cuda13.tar.gz`, sha256 `43fb8c3eaad492f60a69ec91c6491f93777a046bc87eec9815c39bbd8c31b9a7`.
- Reference system is RTX3060 12GB, i5-12400, 16GB DDR4. Claims: ordinary decode 69.1 tok/s; batched DFlash2 coding 195.3 peak/about190 sustained; BasinKV 8K populated decode 128.9 tok/s.
- Validated acceleration is NVIDIA/CUDA SM86. Windows is compile/package/stub smoke, not GPU runtime proof. macOS/Vulkan/SYCL/CPU use generic upstream paths; Betelgeuse acceleration is NVIDIA-validated only.
- Batched DFlash2 verification is explicitly experimental and **not bitwise-identical** to sequential verification on every prompt. Strict exact execution cannot use that mode without a separate exactness proof.
- Host-KV serial verification can be gather-bound; their high result depends on CUDA graphs, hot KV sizing, phase-aware prefill/expert cache behavior, and MXFP4 kernels.
- Source confirms the correct Qwen4 tap: `llama_set_embeddings_layer_inp_attn(ctx_tgt,true)` uses attention-mixed `cur`, not `hc_stream_mean`.
- Portability conclusion: not wholesale portable to Vulkan/Polaris within sprint. Useful portable ideas are the attention-mixed tap, splithead DFlash head algebra, bounded rollback/adaptive width concepts, and the explicit exactness warning. CUDA-specific batched verification/MXFP4/host-KV paths are not RX570 evidence.

### QSA host-RAM KV discussion

Source: <https://github.com/ggml-org/llama.cpp/discussions/34013>; branch `Tsukabe-Admin/llama.cpp feat/qsa-ram-kv`, commit `0d2bdfa1703a9b2302780a145674d9271f2c4757` dated 2026-12-12, MIT license. Documentation sha256 `5dfebf1b2d7f95d172ba7e6aaa9bbb10b787f99fe850b895e851139008ef0b5e`.

Key facts:

- Strictly opt-in `LLAMA_QSA_RAM_KV=1`; upstream behavior unchanged when unset.
- CUDA uses `cudaHostRegisterMapped`; Vulkan uses `VK_EXT_external_memory_host` with zero-copy GPU-LRU where supported. CPU deterministic reference and test-backend-ops cases exist.
- Current branch includes an AMD host-import guard (`vendor_id != VK_VENDOR_ID_AMD`) because amdgpu re-faults imported host pages; AMD falls back instead of using the fast zero-copy path.
- At 512K q8_0/q4_0, host KV consumes about 5.43 GiB anonymous resident RAM. This alone violates the strict <=2 GiB RAM gate.
- At short contexts where KV already fits, prefill is slower and decode has little/no benefit. It is a long-context memory tradeoff, not a near-term accepted-token speed lever.
- Strict conclusion: not viable as a strict 128K-1M mechanism under <=2GiB attributable RAM. Possible best-practical long-context mechanism only after careful owner-host-memory accounting, and Vulkan/Polaris requires a separate path because zero-copy host import is guarded off on AMD.

### Strata issue 9394

Source: <https://github.com/Niko1221/Strata/issues/9394>, extracted text sha256 `8c9e62a7c7406bd7ece9eafeaacf6118bf60b0abb47dc908b405c70156543699`.

Key facts:

- RTX3060 Laptop 6GB, Windows 11, CUDA13/Ampere, 32GB RAM, PCIe4 x16, WD Blue SN5000. Not RX570/Polaris and not <=2GiB RAM.
- DFlash2 `selq4` with `--spec 4 --draft-conf 0.70` reached 74.8-89.3 tok/s in controlled coding prompts and sustained about 71-78 tok/s in 55K-62K coding sessions, with reported 84-93% draft acceptance.
- Required large pages, PCIe ASPM off, iGPU desktop offload, `--ple-io mmap`, calibrated STRP profile, `--ram-keep-gib 5`, and a 15.54GB GSQ shard plus 11.52GB PLE shard. This is a host/PCIe/memory-tuned CUDA system, not strict physical-SSD evidence.
- In-file MTP regressed at small VRAM because wider draft/cache interaction reduced expert-cache hits. This agrees with prior streaming-target closure.
- Portability conclusion: useful evidence that trained DFlash2 can be strong in a host/PCIe-resident or partially resident implementation, but it does not prove strict SSD-byte viability, exactness, Vulkan/Polaris feasibility, or <=2GiB RAM.

### Strata q4lite direct reproduction performed earlier in this sprint

Strict-memory q4lite reproduction (`vramcap6144`, `rambudget1200`, direct PLE, T4 CUDA diagnostic) showed:

- SSD-tier DFlash2 cannot run because the SSD expert stager disables CUDA graphs while DFlash2 window verification requires graphs.
- Exact-mode MTP width1/width2 still had 4/5 exact prompts in strict SSD mode; host-RAM exact MTP width2 was 5/5 exact but slower than nospec (16.36 vs 17.56 tok/s) at about 7.8GB RSS diagnostic.
- Host-RAM DFlash2 width8 was much slower than nospec (9.59 vs 18.88 tok/s) and still 4/5 exact.
- A longer strict nospec gen128 control still read 55.46 GiB for 640 final outputs (about 93.1 MiB/accepted output), with 7.09-8.62 tok/s and maxRSS 1.96 GB; this is far above the strict 14 MB/output budget even before exactness/quality/package failures.
- Therefore public Strata q4lite trained drafting is not strict viable in the tested implementation and is not owner evidence.

### Official Qwen Dec7/Dec8 MTP revision

Source: <https://huggingface.co/Qwen/Qwen4-35B-A3B>, Apache-2.0. HF commit `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` dated 2026-12-07 is titled "Update MTP weights (1207)" and current revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` dated 2026-12-08 has the same title. The Dec7 commit changed README plus target shards 31-33. Index sha256 at current revision: `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`.

Measured from the safetensors headers, the 31 `mtp.*` tensors contain exactly 1,717,249,536 B of BF16 payload (about 1.64 GiB), dominated by 256 experts: `gate_up_proj` 1,073,741,824 B and `down_proj` 536,870,912 B. Tensor-level ledger sha256 `3f777a7e1d5a59575215aaf54cd297bfa505040e5455afb4d104e3c0435ca8f2`. This is far larger than Sagittarius MXFP4 DFlash2 (221,253,280 B) and drafts only a narrow MTP-style path rather than a trained width8 block. Prior integrated-MTP width1/2 measurements closed the streaming denseC regime as exact but byte-negative. They did not close the resident REAP66 regime: the new bounded grouped measurements below show reduced-vocab official-MTP width1/width2 are compute-positive with zero warm reads. This still is not strict-viable because quality/concurrency/memory/context gates fail, but it is now the best measured single-stream speculative candidate.

### RadixArk / Orbit DFlash2 checkpoints

RadixArk revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, Apache-2.0, BF16 safetensors 790,326,352 B sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`. Orbit long-context fine-tune revision `8aa791792642010f3a70596a1148d280b8d92dd8`, Apache-2.0, 790,326,328 B sha256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`.

Key facts:

- Architecture is width8: one anchor plus seven proposals, selector rank256/topk16, five causal GQA draft layers.
- RadixArk pooled AL is 4.664 greedy / 4.354 sampled across its public harness; math/code are stronger than MT-Bench/prose. Evaluation used GB300, NVFP4 target, BF16 draft KV, context40960 and concurrency64, so it is not low-memory single-stream proof and does not establish full-context acceptance.
- Orbit is a long-context fine-tune and claims lossless verification as a property of correct target verification, but provides no strict resource or byte ledger.
- Sagittarius MXFP4 is the practical small GGUF derivative used here; at 221MB it is negligible relative to the strict package and avoids the 790MB BF16 payload.

### NInfer public evidence

Sources: iosub doc sha256 `b950110a34adc558b58055162eb986745496fa2e198197c1f6aad7d9c9177fb2`, iamwavecut doc sha256 `f69e5218b4a5284247c775d21bcf1e9a6075b0861d0b46f707ee33eebbb270fd`, Apache-2.0, current master commits `09bb76d0d297c404f89153343d2f8ef23be230c0` / `63d1f4663f9b312be9ac597c7a7a0cc130f316ec`.

Key facts:

- High numbers are CUDA RTX3090/RTX5090 with high-power cards and often all experts GPU-resident or host-resident. They are not RX570/Vulkan, not <=6GiB VRAM, and not <=2GiB RAM.
- DFlash2 width4-6 gives large gains for math/code but weak or negative results for prose, especially sampled prose. This matches our resident width4 domain split and the RU acceptance weakness.
- The docs state that every greedy run with drafts wrote the same tokens as the same run without drafts. That is useful independent evidence that block drafting can preserve outputs in a correct verifier, but it is not proof for canonical llama.cpp/Vulkan/Polaris.
- Long-context host-expert speed is host-memory/PCIe evidence, not physical SSD evidence. No strict 14MB/output accounting is published in these docs.

### QEngine public evidence

Source: <https://github.com/bpx03/QEngine/blob/main/docs/models/qwen4-35b-a3b.md>, commit `df5f18d2f4c32adc73c4c0790882c4b6ea7a4cf5`, doc sha256 `606f25d3182bf89a80f5b719e177b43f24004b38a66a0d897c64d142e670ae3b`, MIT license.

Key facts:

- DFlash2 helps code (+28% in one 2xRTX3090 comparison) but narrative is neutral; adaptive width falls back to MTP for non-English/multiple conversations.
- Small-VRAM mode explicitly disables DFlash2 because larger verify blocks touch more experts. This externally confirms the denseC expert-union byte cost found in our measurements.
- One 8GB card can reach about 83 tok/s short only in a host-memory configuration requiring up to 64GB RAM for experts plus n-gram table. This violates the strict <=2GiB RAM gate by more than an order of magnitude.
- Disk-tier one-card results with 16GB host RAM are about 37.5-38.7 tok/s on a Gen4-NVMe RTX3090-limited simulation, far below 100 tok/s and still far above strict RAM. 2x8GB/2x12GB results are not relevant to single RX570.
- QEngine disk tier is Linux-tested only even though Windows shares the code path. It is useful systems evidence but not a strict owner implementation.

### MoE-CORE / MoE-Infinity

MoE-CORE arXiv `2610.01950` HTML sha256 `6e44a582870fb97bdb7b356095028ba839675d7ebeb58e0a63731a01a23b5f7a`; MoE-Infinity README sha256 `a6260fe0ed66f5224778020c8d976859f71b795771b2916d754390a5c3021fd4`, Apache-2.0, commit `a306c25df26f0669d3d3636cf1e417e48bf057c1`.

Key facts:

- MoE-CORE's main configuration executes router-selected experts exactly, but reported exact-mode TPOT is 38.0-44.8 ms on DeepSeek and 206.6-220.5 ms on GLM under an 84GB NPU-memory cap. Even its best approximate substitution + MTP configuration is 21.5 ms (46.5 tok/s) and not exact. This does not close 10ms/token exact strict throughput.
- The arXiv HTML says "The code is here" but exposes no repository link. No Qwen4 implementation was identified.
- MoE-Infinity is CUDA/PyTorch host/SSD expert offload with activation-aware caching/prefetching. Qwen4 is not in its compatibility matrix and even smaller-model guidance recommends >=16GB VRAM. It is conceptually relevant but not a portable strict implementation.

## BF16 Radix helper control

The verified BF16 helper (`801,484,960B`, sha256 `25dd9aaee54d4120e9d1e78792ad9c93ff10325068c48fe3b593f49646bb5b9f`) was tested once in grouped denseC RU+EN width4. It was exact4/4 but did not materially improve acceptance (RU25/84, EN29/64 versus Sagittarius RU24/89, EN28/68), did not produce a consistent speed benefit, and increased width4 process VRAM to about5947MiB versus about5412MiB for the Sagittarius RU reference. It is therefore closed permanently. Probe sha256 `9df563a1086a21e7e59f9980f368ee5214cbad716cee8348272d18c5befcbd57`.

## Current decision

1. **Strict release: FAIL/INCONCLUSIVE, no GO.** No measured or audited mechanism reaches 100 accepted tok/s under 14MB physical SSD/output with <=2GiB RAM, <=6GiB VRAM, Polaris/Vulkan, true128K-1M context, exact execution, and BF16-like quality. Actual ctx131072 memory smoke on compact resident REAP66 already used 8183MiB process VRAM nospec and 8445MiB width4, before ten concurrent requests.
2. **DFlash2 mechanics are real in canonical llama.cpp after v13.2/v13.3.** Correct attention-mixed target taps plus splithead logits produce real acceptance and exact greedy output under conservative batch-invariant controls. Wrong feature taps collapse acceptance; default Vulkan batching is not reliably exact on denseC RU.
3. **Grouped batch-invariant Vulkan mode is validated in bounded controls.** It preserved exact greedy IDs in denseC RU, resident REAP66 core, batch8/16/32, repeated-long-prompt, adaptive, width7, and sampling-smoke controls. Grouped nospec also exactly matched serialized exact-control denseC RU/EN references, so the evidence is not merely self-consistency. These remain bounded T4 diagnostics, not a proof for all shapes.
4. **Resident REAP66 DFlash2 width4 is a strong speed candidate but no longer the best single-stream point.** Fixed width4 grouped exact reached mean36.96 vs28.54 accepted tok/s (+29.5%) with zero warm process/disk read bytes; pmin0.5 reached37.09 vs28.35 (+30.8%) with much higher draft efficiency. Repeated-long-prompt width4 reached48-51 vs26-27 tok/s in an ideal repetitive case. REAP66 is degenerate until quality recovery succeeds, so this is not yet a usable-model quality claim.
5. **Width7 is rejected.** Grouped resident width7 was exact but mean32.11 vs28.81, worse than width4, with severe RU regression. Width7 increases rejected expert-union verification work; trained block size alone does not make it faster.
6. **denseC width4 is exact but not a universal practical win.** It improves code strongly and math modestly, is roughly neutral on EN, and fixed width4 regresses RU. It also increases process-read bytes/output by about22% because verification touches a wider expert union. It is not strict-viable and should not be enabled universally for streaming denseC.
7. **Draft checkpoint variants:** Sagittarius MXFP4 remains the practical draft. Ponzles Q2 was exact but worse. The 801MB Radix BF16 helper and newly converted OceanZ BF16 did not materially improve denseC RU/EN width4 acceptance and cost about535-560MiB more process VRAM than MXFP4. OceanZ width7 is exact but strongly speed-negative and only mixed versus Sagittarius (RU slightly better, EN worse), while costing about529MiB more process VRAM; it is closed permanently for this sprint. Quantizing OceanZ was not justified because target verification dominates and no acceptance benefit was measured.
8. **Sampling:** rejection sampling `min(1,p/q)` plus residual `max(0,p-q)` passed a 5000-randomized-q statistical unit test, and the DFlash2 probabilistic selector path generated nonzero-acceptance output without crashing. Finite stochastic tests are not proof; exact batch-invariant controls remain necessary because target numerics determine which distribution is preserved.
9. **External systems are not drop-in RX570 solutions.** Betelgeuse/Strata/NInfer/QEngine high numbers depend on NVIDIA/CUDA, host RAM/PCIe tuning, or large memory. They confirm the direction and domain dependence but do not satisfy strict owner gates.
10. **Ten-way concurrency is exact but not useful in the current runtime.** In a bounded ctx2048/b64/ub8 probe with ten independent n32 requests, grouped width4 outputs exactly matched sequential nospec 10/10, but most requests generated only1-3 draft tokens total with zero accepted; only the straggler showed normal drafting after effective concurrency fell. Per-request accepted decode averaged2.50 tok/s (not summed), speculative concurrent wall was17.86s versus12.60s nospec, process VRAM peaked6147MiB, and VmHWM/RssAnon were about3.91/3.27GB. Thus it fails memory and provides no concurrent speed benefit. Probe sha256 `ce71381fe47b21f46ec8bfb967795c550dc42b1efd67103d0b88299b5180b02c`.
11. **The concurrency collapse is not merely pmin gating.** A pmin0 control let full-width drafting continue (~110-114 generated draft tokens per request), but truly concurrent requests accepted only0-1 of them; exactness remained10/10 because verification protects final outputs. Concurrent wall became34.50s versus12.65s nospec. Probe sha256 `dbd0be81dc96f6c1b98533f57fb1142a7376346fd6666187748ad8066c09790c`.
12. **Official sparse MTP width1 is compute-positive in the resident single-stream regime.** Using the reduced-vocab rv64europlus Q2_K/IQ1 draft, grouped exact resident REAP66 matched nospec token IDs8/8; warm repeats averaged33.68 versus28.53 accepted tok/s (+18.1%), with high acceptance even for RU (39/55,70.9%). Warm reads were zero after first expert coverage; process VRAM peaked5507MiB and VmHWM was1.841GB. This is a degenerate-target/T4 diagnostic, not strict evidence. Probe sha256 `a1696856c91742218916a6c6fb16e667c27dcb670a1f6a54f4ab2efdb847c14b`.
13. **MTP width1 remains mechanically correct but is not a concurrency win.** In the incidental ten-way probe it did not collapse like DFlash2 (about9-15 accepted of16-22 drafts per request), but exact outputs came at 23.86s wall versus12.58s nospec because width2 verification adds work to an already compute-bound batch; process VRAM6202MiB and VmHWM about3.96GB also fail strict. Probe sha256 `80e68c3deef16ce2540bec3ede67b62b576fe176f0eb7876355c1220ef6bf22f`.
14. **MTP width2 is the best measured single-stream speculative candidate.** Grouped exact resident REAP66 matched nospec token IDs8/8; warm repeats averaged37.70 versus27.79 accepted tok/s (+35.7%), including RU35.50 without the RU collapse seen in DFlash2. Process VRAM peaked5509MiB and VmHWM was1.864GB; warm reads were zero. The width sweep is closed at width2 because width1 was slower and width3+ was not justified. Probe sha256 `67ee2a6dc07b18db2ee6312673b9f5dcf51a0738a4fa9207329072f7f6a8b6d4`.
15. **MTP width2 passed bounded batch/prompt/seed exactness controls but fails true-context memory.** b8/b32 math/code were exact2/2 each and first48 greedy IDs matched b8/b16/b32 in both nospec and width2. Repeated long-prompt math/code was exact2/2 with decode mean38.84 vs26.01 tok/s in an ideal repetitive case. Seed2000 math/code/RU/EN was exact4/4 and remained speed-positive cold (25.02 vs21.23). However the actual ctx131072 memory smoke used8903MiB process VRAM for width2 versus8183MiB nospec, decisively failing the <=6144MiB strict gate before concurrency. Probe hashes: b8 `cb10afc9e2e7cb26b96d423c98c121747dc9851598211b6047a6f7ac06feb558`, b32 `0bf2f5682c7406b6e9a09599c9c9b9d6a1512ef5b56d2e1344adc1a10ffeab0c`, long `90638d3f02120070263f84e786340bc8ed99e027e87a9908e30b55be39eef0fe`, seed `fe1c4a0ff04efc69ec13e5b9bd8063443bf581fba01e44012bbb333114338b50`, ctx128K `ee5aba2f663655f84613fdb9d5a69f15ebfec44bd861a5ddd5081589074fa3a4`.
16. **Memory composition is workload-history dependent.** A dedicated smaps probe showed single ctx1024 nospec at VmHWM902MB/process VRAM5177MiB, while ten ctx2048 concurrent nospec requests ended at VmHWM2.105GB/RssAnon1.495GB/process VRAM5806MiB and MTP width2 at VmHWM2.573GB/RssAnon1.710GB/process VRAM6229MiB. Anonymous execution-state memory, not model file size alone, drives the concurrency increase; `/dev/nvidia` mappings are also physically resident and cannot be ignored under the owner accounting rule. Probe sha256 `863157c60997131049bbb2b420c0a11e88ca217facc8e2bc18f5ab207d8bd98d`.
17. **Foreign cache-incomplete REAP128 closes MTP width2 there.** The downloaded foreign REAP128 artifact matched exactly8,801,749,184B sha256 `17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19`. In the bounded grouped exact official reduced-vocab MTP width2 control, outputs matched nospec8/8, but speed was not robustly positive: all-rows mean13.50 vs13.65 accepted tok/s; first-pass mean13.48 vs12.97 (+3.9%) and warm-repeat mean13.52 vs14.33 (-5.6%). Wider speculation increased the expert-union traffic: mean process and whole-device disk reads were32.26 vs26.93MB per accepted output overall,33.92 vs29.15MB first-pass, and30.60 vs24.71MB warm-repeat; all are far above the strict14,000,000B/output budget. Process VRAM/VmHWM were5762MiB/1,864,396,800B width2 versus5419MiB/1,557,856,256B nospec. This foreign-selection artifact is only a fallback/control, not quality-valid. The per-arm GGUF ledger is not valid for the speculative arm because loading the external draft resets/overwrites the global ledger; row-level process and whole-device disk counters are the primary traffic evidence; they agreed exactly on every row in this probe. Probe sha256 `979494ec70ecd0e5f1d5ebdc1e8ce5e3c56b92ae3ae567fcea2a6b77353c0218`.
18. **Integration condition:** only consider resident-regime speculation after REAP66 recovery quality passes. The best measured single-stream candidate is official reduced-vocab MTP width2 grouped exact on fully cached resident REAP66; it is rejected for cache-incomplete foreign REAP128 because traffic rises and speed does not. DFlash2 width4 remains a close resident-REAP66 alternative for single-stream but is currently unusable under true ten-way continuous batching. Revalidate exactness, quality, memory, and concurrency on recovered quality-valid weights before any integration. Otherwise keep nospec canonical.

## Files

- Machine-readable audit: `RESIDENT_DFLASH2_AUDIT.json`
- Raw v13.2 REAP66 probe: `raw/reap66_v132_widths_probe.json`
- Wrong-feature negative control: `raw/reap66_wrong_feature_negative_control_probe.json`
- Server logs: `raw/reap66_v132_*.server.log`
- denseC blocker logs: `raw/densec_v132_width7_blocker/`
- Strata q4lite raw logs/harness: `raw/strata_q4lite/`
- Resident MTP width1/width2 and validation raw probes: `raw/reap66_mtp_rv_width*/`
- Concurrency and memory-composition raw probes: `raw/reap66_grouped_width4_concurrent10_ctx2048*/`, `raw/reap66_mtp_rv_width1_concurrent10_ctx2048/`, `raw/reap66_memory_composition/`
- Foreign REAP128 MTP width2 control raw probe/logs/release-part hashes: `raw/reap128_mtp_width2_control/`
