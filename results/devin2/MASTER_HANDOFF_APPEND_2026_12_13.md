# Devin2 append 2026-12-13 — owner directive: quality-preserving speed opportunities + regression harness

## Exact owner prompt (abridged reference)
"Deliver practical same-checkpoint quality-preserving speed opportunities: inspect actual tensor census and route traces, identify reversible packing/layout or lossless compute skips (not assumed savings)... If genuinely new resource-feasible candidate exists, implement actual packed artifact... otherwise deliver a bounded quality regression harness for coordinator's new runtime (matched logits, greedy, RU/PL/EN/code/math, vision later)."

## Results

### 1. Tensor census + lossless audit — TENSOR_CENSUS_LOSSLESS_AUDIT.json sha256 10c8facc430911f39a088a04c568a47d42ec25c0dfe5f1cfa25cdff4f5cf139d
- Census of real hybrid artifact: routed experts Q3_K 13.84GB (72%), PLE packed I8 3.23GB (16%), output Q5_K 0.35GB, attention 0.81GB, ssm 0.22GB.
- Lossless entropy coding measured DEAD on real tensor bytes (zlib-9/lzma-6, 4MB samples): ratios 0.98-1.00 everywhere; best 2% on token_embd (5.7MB), 1% PLE (32MB). Quantized tensors are entropy-saturated.
- No reversible packing/layout or lossless compute skip exists beyond what the design already implements (topk routing, sparse attention, fused gate_up, I8 PLE). Weight tying is lossy not reversible.
- Speed arithmetic stands: SSD miss floor ~49MB/forward vs 14MB/output budget = 28.6 tok/s lossless ceiling; quality-preserving levers exhausted at byte level.

### 2. Quality regression harness — results/devin2/quality_regression/
- HARNESS_MANIFEST.json sha256 cf700abce3200e95e804c556349fbbc2573a1a25d8cf5801e9b704aa3fb3eb9d
- Usage: `run_regression.sh MODEL.gguf OUTDIR [BINARY]` — parallel 6-domain teacher-forced KLD vs pinned BF16 reference logits, outputs machine-readable REGRESSION_RESULT.json.
- Domains (independent val split): english doc001, json_tool doc007, math doc011, polish doc017, python_code doc023, russian doc029.
- Baseline current candidate (validated logs, same protocol): english 0.4262, polish 0.3593, math 0.0263, json_tool 0.0104, python_code/russian in baseline_hybrid/REGRESSION_RESULT.json. Natural-language tails dominate — consistent with all prior findings.
- Binary requirement: patched integration runtime llama-perplexity (build-rt); stock build-cpu cannot load hybrid layout.
- Vision harness: not included (marked limitation).

No new resource-feasible candidate exists; no training run; fallback untouched.

## 2026-12-13 expert low-bit downstream lane (coordinator prompt 16:36/16:39 UTC+1)

Exact prompt: tensorwise routed-expert low-bit sensitivity matrix (all-q2_K, asymmetric gate_up/down q2/q3, IQ2_XXS boundary, IQ1 if tooling faithful), staged effort: captured-state screen first, downstream only for all-q2 reference + best asymmetric + IQ1 if not catastrophic; exact byte accounting and hashes mandatory; no runtime integration.

Results: BOTH downstream arms CATASTROPHIC. all_q2_K mean KLD 0.4767 (delta +0.2754 vs production 0.2013); guq2_dnq3 mean 0.3696 (+0.1683). Polish/english/russian dominate damage. Captured-state screen (BF16 originals, layer0): down-projection more sensitive than gate_up; iq2_xxs dominated by plain q2_K even with genuine imatrix; iq1_s catastrophic locally (0.330, 10x production); iq1_m absent from ggml build (exact tooling gap). FINAL VERDICT: routed-expert low-bit path closed downstream — degradation catastrophic not graceful at every q2-range point; IQ1-range byte arithmetic (only path approaching 14MB/token) unreachable quality-wise. Artifacts: EXPERT_LOWBIT_DOWNSTREAM.json sha256 49a6725151292abadfb8e8198bb5c7a6c7de4e1f7f992e5b31d6a6ab093dd411, EXPERT_LOWBIT_CAPTURED_SCREEN.json sha256 76944fc7475b4e60ade10c8cf1802bc968727ea0d90a83a3df2adc1561698ad3. Diag gguf sha256: allq2 87cca1d2a3d44ae0e5df97814f6be1e04886089eff971018f9f5e5527087a4e4, guq2dnq3 80eb573ecb1059358ab761c968e8b26ab9c88f34e1c8ab96936065938acac490 (deleted post-hash, bit-reproducible).

## 2026-12-13 dense mixed combined downstream lane (coordinator prompt 17:50 UTC+1)

Exact prompt: validated dense mixed precision combinations A) hc_down_inject q8->q4 + shared_expert q5->q4; B) A + router f32->q8; C) B + attn_q q6->q4 if B acceptable; paired downstream, per-domain deltas PL/RU, flip-rate/router caveats, machine-readable artifact + hashes.

Results: ALL THREE COMBINATIONS QUALITY-NEUTRAL. A (100.9MB/token scan saving) delta -0.0058; B (162.5MB) delta -0.0056; C (205.8MB = 12.2% of dense scan) delta -0.0043, marginal polish +0.0025. Router q8 flip measured: 4.67% rows >=1 top8 flip, overlap 99.4%, downstream unchanged. No interaction blowup. First quality-free dense byte reduction with paired downstream evidence. Artifact DENSE_MIXED_COMBINED_DOWNSTREAM.json sha256 15d4c8477fd6cb91ec76ce92beff228e32f7cedaf71ae239e847532d14aa1af8. Methodology upgrade: real packed substitution (actual kernel paths) vs prior f16-effective.

## 2026-12-13 denseC+splithead combined downstream gate (coordinator prompt 18:50 UTC+1)

Exact prompt: build/evaluate actual combined dense-mixed-C + split-head-prefix65536-q4low downstream diagnostic; incremental dense arm if needed for package gap; mmproj vision census.

Results: GATE PASSED — combined quality-neutral mean KLD 0.19732 vs baseline 0.20128 (delta -0.0040), polish worst +0.0023, no interaction blowup. Incremental arm unnecessary (coordinator integrated artifact headroom +184.9MB). mmproj census: F16 fallback 267.7MB in 27x ffn_down — lever exists but quality BLOCKED on missing vision harness, not required for gate. Artifact DENSEC_SPLITHEAD_COMBINED.json sha256 22d22aacf64698b6f41740716ab6d759049f8cd51f51a23f88ee22f0f88c39fb. Diag gguf sha256 9c18b990a3621f08139c796a4e9b43c69db2b6e07d5feb832278d8e607ea393e.

## 2026-12-13 denseC real artifact recipe (coordinator prompt 19:10 UTC+1)

Exact prompt: make denseC+splithead real rather than projected — reproducible procedure/tools/inputs, coordinator-executable recipe with exact hashes, quality boundary statement.

Results: real denseC artifact already exists byte-exact (diag_C IS real packed, not f16): sha256 d94a057942c1efa99a4a4b5d47432b443911e2374bd55a392683aceb52134276, bytes 18,941,933,048 = production minus EXACTLY 205,783,040. Recipe pack published as github release densec-recipe-v1 asset denseC_recipe_pack.tar.gz 527,437,282 B sha256 c9452119150f2f23c53a6be6fc422fe2d78176db54b829212e1775e2c8686662 — all 250 packed intermediates + spec + rewrite script, one-command rebuild. Quality boundary: validated gate conservative-noisier than real artifact (f16 rounding of output head only in diagnostic). Artifact DENSEC_REAL_ARTIFACT_RECIPE.json sha256 f35eb3dba1579ffa52cbc856aef950a68f8efe2fdd971b786191d9a3f6c340d2.

## 2026-12-13 denseC recipe audit (coordinator prompt 19:14 UTC+1)

Audit verdict PACK VALID: coverage exact (250/250 intended tensors, complete layers), zero accidental rewrites (output/experts/MTP absent), packed sizes match ggml block arithmetic exactly, integration disjoint. Flag documented: ffn_gate_inp_shexp tiny f32 vectors correctly untouched. Post-build validation battery specified: byte census diff + payload identity + one-doc KLD smoke, no full rerun required (denseC byte-identical to measured artifact, real split-head strictly less noisy than validated diagnostic). Artifact DENSEC_RECIPE_AUDIT.json sha256 2de45146a03d97c643e450f2c9228a0edf20ed51c078ed0005f3bd5e6ff189f9.

## 2026-12-13 router topk reduction frontier (coordinator prompt 19:34 UTC+1)

Exact prompt: measured router top-k reduction quality frontier — exact v9 router behavior first, metadata-only/minimal-runtime diagnostics topk 8/6/4(/2), paired fixed-teacher downstream per-domain, exact byte scaling separating logical vs cache-hit physical, layer-selective test if catastrophic, fail-closed verdicts.

Results: CLOSED as quality-preserving. Router semantics verified in source (softmax-all -> topk -> renormalize kept -> scale). --override-kv validated: k8 control bit-identical 0.20128. top6 +0.0457 (not quality-neutral at 25% logical saving), top4 +0.3470 catastrophic, top2 +2.0086 extreme. Structural cause: experts 5-8 carry ~40% of renormalized mixture (softmax mass nearly uniform, captured layers 0-2). Layer heterogeneity weak; layer-selective not pursued with exact blocker. Combined closure: expert bytes irreducible by either requantization or activation-count reduction at preserved quality. Artifact ROUTER_TOPK_REDUCTION_FRONTIER.json sha256 3e64bdeb4199e89078b2dbdd5e595011a0063f4ddc74dd4f12c67f69efc68116.

## 2026-12-13 hidden sparsity oracle + cross-expert screen (coordinator prompts 19:51/19:54 UTC+1)

Exact prompt: cross-expert structure compression feasibility screen (redundancy/aliasing/vector quantization) + priority-reordered oracle hidden-topk quality frontier first.

Results: ORACLE PASSES — k384 quality-neutral (-0.0026), k256 near-neutral (+0.0056), k128 material cost (+0.062). Only surviving payload-reduction mechanism; continue to predictor feasibility. Cross-expert aliasing KILLED (orthogonal experts, aliasing err 0.77 even at 2x). PQ better than scalar q2 in weight space (0.060 vs 0.096) but inference-labeled insufficient vs catastrophic downstream threshold. Artifact HIDDEN_SPARSITY_ORACLE_XEXPERT_SCREEN.json sha256 5a24146da5da05a0234d44f11ee98961556fc110ebb80233acce43ca1b7730ed.

## 2026-12-13 hidden sparsity exploitability — triple closure (coordinator prompt 20:15 UTC+1)

Exact prompt: oracle granularity gap k320/224/192/160, rigorous ML predictor screen train/test, superblock group-restricted offline analysis. Key decision: is hidden sparsity physically exploitable.

Results: KILLED by triple independent closure. (1) exact oracle curve: k256 +0.006 max quality-feasible (2x only), k128 budget-required +0.062 fails — no width satisfies both. (2) predictors capture 0.52-0.62 (ridge/mlp) or 0.79 (coarse-weight) vs oracle 0.90+ required — insufficient. (3) aligned-group restriction caps 0.73-0.78 vs 0.98 oracle. Expert byte wall closed as a class from all measured directions. Artifact HIDDEN_SPARSITY_EXPLOITABILITY.json sha256 33f81c66a2637829aefd1836445ca6ded086386ab966f946a89a01c04a206058.

## 2026-12-13 input-subspace progressive audit (coordinator prompt 20:26 UTC+1)

Exact prompt: audit/test PCA progressive input-order mechanism — methodological validity, downstream quality of true truncation at p512/384/256, requant cost of rotated weights, permutation-only approximation. Do not rewrite 19GB.

Results: CLOSED. PCA direction confirmed but magnitude lower under strict train/test (0.73/0.76/0.78 vs coordinator 0.834/0.883/0.918 — flagged possible overfitting). TRUE TRUNCATION catastrophic: hidden relL2sq 0.303/0.235/0.188 at p256/384/512. Rotation does not hurt quantization (positive incidental). Permutation nearly matches PCA at zero cost — moot. Mechanism closed via either truncation-failure or inherited sparsity closure. Artifact INPUT_SUBSPACE_PROGRESSIVE_AUDIT.json sha256 1f68488fe7ede740b396da79176ed900804e5d83d46ad251f6489ac4c987611d.

## 2026-12-13 router semantics audit + distillation prep (coordinator prompt 20:50 UTC+1)

Audit: all offline artifacts used UNWEIGHTED expert inputs with mixture weights at output — matching pinned llama.cpp semantics; closures stand, no rerun. Distillation prep: expert-granular row surgery expressible with zero runtime changes (gate_up 1024 rows/expert, down 2048); true bottlenecked factorization blocked on gguf/kernel shapes (runtime dependency); weight-level SVD surrogate available. Minimum battery proposed. Artifact ROUTER_SEMANTICS_AUDIT_DISTILL_PREP.json sha256 359b308ba2caf0b03d3e0afdc2b762c217df476d7e7818bd0a17b5bab12fdb3f.

## 2026-12-13 GPTQ activation-aware screen (coordinator prompt 20:56 UTC+1)

Exact prompt: correct small GPTQ-like activation-aware quantizer for layer0 top experts, RTN vs GPTQ 2/3bit gate_up/down/combined, train/test split, compare against oracle reference thresholds; propose row-surgery diagnostic if quality-plausible, else fail-close.

Results: FAIL-CLOSED. GPTQ improves RTN only 5-8% (3bit combined 0.167-0.216 vs 0.179-0.221); best case 1.8x above near-neutral reference 0.093 before 40-layer compounding. 2bit dead both methods. Bonus arithmetic: 3bit groupwise only 12% below production q3 payload — even pass offered little. Artifact GPTQ_ACTIVATION_AWARE_SCREEN.json sha256 c450ab5ac5e7d88d6226377d016b3dbc10e0c9912cce3d02c060c036bec1b210.

## 2026-12-13 Sparse activation-aware screen (coordinator prompt 21:11 UTC+1)

Exact prompt: SparseGPT/OBS-style pruning screen layer0 top experts, magnitude vs OBS-compensated, 50%/75%/2:4, gu/down/combined, direct output error + byte arithmetic, fail-close if no quality-safe config at >=3x byte reduction.

Results: FAIL-CLOSED. obs50 quality-plausible (0.045-0.063 below 0.093 reference) but only 2x max and index arithmetic eats it (net loss vs dense q3); obs75 (needed for ~3x) error 0.207-0.264 exceeds unpromising threshold. Closure is multiplication-arithmetic — q3 dense already too compressed for sparsity to stack 3x. OBS compensation genuinely effective (2x error reduction). Artifact SPARSE_ACTIVATION_AWARE_SCREEN.json sha256 0208f831c48aebce1306b3d9e9e5b36519165feed597e3f7f7b00260f37126d8.

## 2026-12-13 Frequency-tiered mixed precision screen (coordinator prompt 21:21 UTC+1)

Exact prompt: cold-expert q2 tiering (25/50/75% by routing frequency) vs production q3, mixture-output direct error on captures, package-byte and miss-weighted SSD-byte savings with trace distributions, fail-close if quality fails or saving <15-20%.

Results: FAIL-CLOSED. Quality plausible for cold25/50 (delta over q3 floor +0.0014/+0.0132) but miss-weighted traffic saving only 1.4-7.5% (LRU trace simulation at honest 2GiB-budget cache sizes) — misses spread across all experts in small-cache regime. Package saving 886-1772MB real but cannot reach payload wall. Artifact FREQTIER_MIXED_PRECISION_SCREEN.json sha256 9483ada4304a7a8b718669ca3051db81cc3b094be0bd5e7eba086afb2c4a9f03.

## 2026-12-13 Cumulative MoE ablation screen (coordinator prompt 21:30 UTC+1)

Exact prompt: validate moe_ablate_env patch, measure cumulative ablation quality (layer5 control; 5+10; 5+10+20+30+39) with paired BF16-teacher harness, report KLD deltas and byte/traffic implications. Coordinator distillation direct screens negative (shared p512/r128 0.586/0.503, narrow m256 ~0.48-0.54, lowrank r256 0.28) — row-surgery not justified.

Results: FAIL-CLOSED. Patch validated dose-responsive. layer5 +0.020 (not free, cost in non-English), 5+10 +0.041, 5 layers +0.387 catastrophic superadditive. 5 layers = only 9% package — quality dies before bytes matter. Single-layer PPL scan misleading vs paired KLD. Artifact CUMULATIVE_MOE_ABLATION_SCREEN.json sha256 c64628616e5d314e88351e9833f1f6b2c8dd01fff3a8c74ab1dda15c103f8686.

## 2026-12-13 noNextn trunk quality claim audit (coordinator prompt 21:41 UTC+1)

Exact prompt: audit existing denseC/splithead quality evidence, state precisely what quality claims the noNextn trunk (sha256 2ca8a305..., 18,895,140,416 B) can inherit if no-spec outputs match integrated exactly; identify missing quality gates before best-usable-diagnostic.

Results: NET inherited claim = equivalence to production q3d6 at mean KLD delta -0.004, NOT to BF16 teacher (production gap 0.201 unaddressed — release gate unsatisfied). Missing gates: GATE-A coordinator bit-exact comparison, GATE-B one-document smoke on stripped artifact itself. Package position 19,509,334,944 B total = 490.7MB under cap — strongest achieved. Artifact NONEXTN_TRUNK_CLAIM_AUDIT.json sha256 212aff722eaec4d6688bea3798946580cf43eb45918b93cd64e8ca7691192eca.

## 2026-12-13 NONEXTN generation suite sanity assessment (coordinator prompt 21:57 UTC+1)

Inspected committed NONEXTN_SHORT_GENERATION_SUITE.json: all facts correct (Rayleigh, Warsaw/Vistula, photosynthesis, 17*23=391, square, Paris JSON). Instruction-following drift in math/json_tool cases is 32-token continuation noise, correct answer always emitted first — consistent with diagnostic status, no compression pathology. GATE-A/B closed: best-usable-diagnostic confirmed.

## 2026-12-13 Distillation oracle closure (coordinator prompt 22:16 UTC+1)

Exact prompt: oracle-first bounded lane on shared-input/activation-aware expert reconstruction, target 15-20% real miss-weighted traffic with KLD delta <=0.005, decisive small-scale oracle plus exact arithmetic.

Results: FAIL-CLOSED as a class, two-horn. Oracle optimal per-expert lowrank (Mahalanobis SVD, validated rank512=0): byte crossover arithmetic binding — quality-passing ranks save <7% traffic, traffic-saving ranks fail quality 2-3x over reference; production q3 3.44bit/weight leaves zero room for factorization overhead. Shared basis large traffic (~84%) but measured catastrophic quality (coordinator screens 0.48-0.59). Expert payload wall closed across ALL measured mechanism classes. Artifact DISTILLATION_ORACLE_CLOSURE.json sha256 973e83fa7c2b78299151387cda2342bc1f7e50547065de5759f7db5f750ca663.

## 2026-12-13 Quality recovery oracle (coordinator prompt 22:28 UTC+1)

Exact prompt: assess whether small residual/adapter correction can reduce production q3d6 gap to BF16 within headroom (~238-491MB), oracle-first, measured accept/fail arithmetic, whether anything worth real training run.

Results: FAIL-CLOSED. Surprising positive: quant residual is shared low-rank (60% capture at shared r20). Fatal: end-to-end mixture error reduction only 6.7-8.4% — diffuse error budget (death by thousand cuts across 3 matrices x 40 layers x attention x head). Full correction ~470MB over headroom for speculative gain. Structural conclusion: BF16-noninferiority unreachable in production q3d6 lineage — would require different base quantization at creation time. noNextn diagnostic at production-equivalent quality is ceiling of this lineage. Artifact QUALITY_RECOVERY_ORACLE.json sha256 411e8563d545757911154c0edff4552bbb70651f86fb9c39a8a0f629c0971222.

## 2026-12-13 Practical generation comparison (coordinator prompt 22:55 UTC+1)

Exact prompt: practical generation-quality assessment denseC-noNextn diagnostic vs immutable production fallback, free-running RU/PL/EN/math/code, compression-specific vs baseline-inherent failures.

Results: no compression-specific failure in any domain (math/json near-identical outputs, EN/PL/code equivalent). Critical paired finding: RU code-switching defect ('much' in Russian sentence) present in BOTH prod and cand — baseline-inherent, not compression. Artifact PRACTICAL_GENERATION_COMPARISON.json sha256 fab1c540cba6419f1e7c8f2430329c9ce17df6576a545c7706dcf82710a55707. Local cand gguf sha256 9c18b990a3621f08139c796a4e9b43c69db2b6e07d5feb832278d8e607ea393e (deleted after hash, bit-reproducible via mixedcomb packed intermediates + rewrite_hybrid).

## 2026-12-13 KV-cache quantization quality (coordinator prompt 23:24 UTC+1)

Exact prompt: measure quality cost of KV-cache quantization f16/f16 vs q8_0K/f16V vs q8_0/q8_0 on downstream KLD, memory arithmetic per token, explicit whether q8K/f16V quality-neutral.

Results: POSITIVE. Control f16/f16 bit-exact baseline (validation chain). q8K/f16V mean -0.0039 quality-neutral; q8K/q8V mean -0.0012 neutral with minor polish tail +0.020. Memory: 41KB/token f16 -> 21.7KB q8both (-47%); 32K ctx q8Kq8V 0.70GB fits RAM budget where f16 fails; 128K still over budget even at q8. Caveat: 256-ctx measurement, long-context retrieval accumulation unmeasured. Artifact KV_CACHE_QUANTIZATION_QUALITY.json sha256 8945d19457a73e24d86dcfdcf3f36cb26b70d547e238d94ccf78d09415faec3e.

## 2026-12-13 blk40 draft expert upgrade arithmetic (coordinator prompt 23:58 UTC+1)

Exact prompt: exact byte/package/RAM deltas for blk40 draft expert upgrades (gu q3/dn q4, both q3, both q4, hc_head), whether acceptance measurable cheaply with external draft before 19GB rewrite.

Results: both_q3 +90.2MB fits (headroom 94.7MB after), gu_q3+dn_q4 +126.7MB fits (58.2MB after), both_q4 exceeds cap by 14.9MB. Acceptance measurable cheaply: external draft exact-transferable (acceptance depends only on p_draft vs p_target), plus zero-runtime offline screen first. devin2 asymmetry finding (down more sensitive) supports weighting upgrade toward down. Artifact BLK40_DRAFT_UPGRADE_ARITHMETIC.json sha256 d81b03bcb644feee0f9b564902f11b11d2f54dac04ac36fe1276a0f0ea74647d.

## 2026-12-14 MTP draft quant agreement screen (coordinator prompt 00:00 UTC+1 + correction 00:08)

Exact prompt: offline zero-runtime q2 vs q3/q4 blk40 draft output-agreement screen on captured trunk hidden states; close if identical, else report external probe needed and stop. Correction: blk40 resident — no SSD traffic framing.

Results: MATERIALLY DIFFERENT. MTP source already local (HF snapshot mtp.* BF16). q2 mixture relerr 0.516/cos 0.88, q3 0.266/0.966, q4 0.124/0.992. Lane does not close; external probe spec delivered (standalone small draft ggufs, acceptance probe machinery); stopped for coordinator decision. Artifact MTP_DRAFT_QUANT_AGREEMENT_SCREEN.json sha256 861334944abc2e8f9e9aad24fa0625d72440fd05e7d9ac149c0c613a85b9631a.
