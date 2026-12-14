
## 2026-12-14 01:20 devin2 — external MTP draft artifacts built (q3 lanes)

Prompt (coordinator 00:21+00:27): build full-vocab standalone draft GGUF exactly matching q2 baseline recipe except blk40 experts q3_K (both), plus asymmetric down-q3/gateup-q2 variant; upload with manifest.

Results: BOTH BUILT, VERIFIED, UPLOADED to coordinator.
- v1 both-q3: sha256 ecc48b17942ba8c68924c4d53c12f2d75fea00da3c7b9d7b3fedf5dd88062db7, 664,661,760 B
- v2 dnq3+guq2: sha256 e6eec2a160518d5d85073bff7c5a4275b265214099dc9971e09dfe0adf531d36, 610,135,808 B
- Tensor-type dump verified: overrides exact, 31 tensors, RC=0 both.
- Critical gotcha: llama-quantize --tensor-type is regex_search; bare "output.weight" matches blk.40.attn_output.weight (silent iq1_s requantization + imatrix bail). Anchored '^output\.weight$' required.
- imatrix recomputed locally (same calib file, 14 chunks); blk40 entries absent in any case since production trunk lacks blk40 — controlled for A/B.
- Full recipe/manifest in results/devin2/cascade/dec14_draft_manifest (copy of DEC14_DRAFT_MANIFEST.md).

## 2026-12-14 01:25 coordinator acceptance probe results — blk40 upgrade FAIL-CLOSED

Paired cache3584 pmin0.5 four-case acceptance probes vs exact q2 baseline:
q2 baseline agg decode 7.100 / yield 74 per 192 / batches 143; both-q3 6.200 / 75 / 142; asymmetric dnq3+guq2 5.891 / 75 / 142.
Verdict: FAIL-CLOSED — higher-bit blk40 experts reduce aggregate decode speed (resident memory bandwidth cost) with NO acceptance yield gain (74/75/74 statistically identical). No integrated 19GB rewrite. blk40 quantization lane closed; do not invest further. Quality lanes on hold unless genuinely different critical-path lever emerges.

## 2026-12-14 01:45 devin2 — expert-prediction lane FAIL-CLOSED (coordinator oracle + overlap probe)

Prompt (coordinator 01:35): assess whether next-token MoE expert selections are predictable from hidden state enough to improve cache policy; decisive metric replayed cache byte cost, not overlap.

Lane killed per coordinator finite-horizon Belady oracle BEFORE training investment: even PERFECT next1-token future knowledge captures only -7.0% misses at slots793 (6799 vs baseline 7311; full Belady -41.3%), next2 -12.3%. A hidden-state predictor cannot plausibly close the cache-policy gap — fail-closed as bounded.

Supplementary nearly-free result (overlap probe completed before kill): linear ridge probe on x_blk gate input predicts next-token top8 expert sets with mean overlap 0.4734 vs persistence 0.3944 across 40 layers, document-disjoint validation (train doc001-007, val doc008/009/011). Strongly layer-dependent: L0 0.5804 vs 0.1854 persistence; L39 0.5778 vs 0.2333; middle layers ~equal or worse (L20 0.3850 vs 0.4795). INTERPRETATION: routing IS partially predictable from hidden state (especially early/late layers where persistence is weak) — but the Belady ceiling makes this useless for cache byte reduction. Artifact sha256 0d027e39256965171da5570fbe2264156665c27bb2f38f08dea0b1ee934c8ef0 (results/devin2/cascade/DEC14_EXPERT_PRED_OVERLAP.json). Data lineage: capture_student 9 docs, x_blk_*_ffn_gate_exps_weight.bin format 32B header + per-token [2048 f32 x + 8 int32 ids].

## 2026-12-14 01:55 devin2 — MTP draft adaptation FAIL-FAST analysis (no training)

Prompt (coordinator 01:51): assess trainable MTP draft adaptation — quantify acceptance headroom/error structure, target-in-top2/top5 when not accepted, domain-systematic failures, adapter plausibility; report smallest exact instrumentation if paired logits unavailable; kill early if headroom small.

Results: paired draft-target logits NOT available in any existing capture (only MoE gate inputs/ids). Ceiling: even PERFECT draft caps at +11-12% scan amortization over current 79% width1; realistic small adapter +3-6% (inference). Smallest exact instrumentation = option A: ~20-line logging patch in coordinator's EXISTING acceptance probe harness (harness already computes draft_topk/trunk_argmax/accepted per position — just log them), minutes on T4. Option B (offline replication on devin2 VM) strictly worse: needs 19GB transfer + high-mismatch-risk forward replication. Recommendation: no adapter training unless failures show target-in-top5 covering >=half of 21pp failure mass; diffuse failures = decisive kill. Artifact results/devin2/cascade/DEC14_MTP_ADAPTATION_FAILFAST.json sha256 bc8586c5c9135714a495099b7025e1ce7d083a5f0b809d613ec753065c6767f3.

## 2026-12-14 02:20 devin2 — width1 adapter headroom analysis (interim, pre-width2)

Consumed coordinator width1 capture (sha 653228f8...). Findings: rank2 dominance 8/16 rejections (rank2+3 = 11/16) — ideal adapter target structure; margins NOT razor-edge (mean top1 prob at rejection 0.65-0.82) so calibration rescaling insufficient, input-dependent correction needed; math-only sharp-wrong cluster (2/6 with p>=0.9) = domain-systematic. KEY economics: false-flip symmetry — correcting rejection and breaking correct top1 cost roughly equal, so adapter false-flip rate on 81 correct positions is the binding metric, not rerank recall; even 90%recall/10%falseflip nets only +5-6%. Oracle static replay caps +4.5/+7.9/+8.4% (top2/5/10). Sample size warning: 97 positions one-prompt-per-case too small for training/validation — larger capture corpus is prerequisite cost. Pre-registered fail-fast decision rule for width2 arrival in artifact sha256 c8a6b50372d41f4fc10d537b52560b73af654b014f04892ea6c843262428b5d6.

## 2026-12-14 02:35 devin2 — MTP draft adaptation FINAL FAIL-CLOSED (economic ROI)

Pre-registered rule evaluation on width2+margin captures: width2-no-training does NOT dominate width1 end-to-end (7.485 vs 6.787 tok/s fixed; adaptive 7.584), depth1 shows no decisive diffuse compounding (0.867 conditional acceptance, tiny n) — adapter lane technically open. DECISION: fail-closed on economic ROI before training. Rationale: realistic gain single-digit (+3-6%, oracle cap +8.4%); margin-only heuristics fail-closed at all thresholds so surviving class is hidden-state-dependent = most expensive (new capture instrumentation+corpus+training+validation); precision>>recall constraint severe (81:16 base rate); sample regime tiny; STRATEGIC: MTP net-positivity end-to-end itself unproven (denseC integrated 0.963x speed-negative) — polishing acceptance of a mechanism whose net sign is not established is premature; owner critical path is >10x throughput gap where single-digit levers don't alter constraint structure. Reopen conditions pre-registered. Artifact sha256 164d57a5bfa21785a8a882a4349ba482741614c2d734680d9175c4a2538ad5fd.

## 2026-12-14 02:50 devin2 — small dense draft lane FAIL-CLOSED at inventory

Prompt (coordinator 02:36): inventory tokenizer-compatible small dense Qwen drafts, design proxy, acceptance/depth arithmetic, fail-close if no compatible model.

DECISIVE inventory finding: Qwen4 uses a NEW 248,044-entry tokenizer — Qwen3/Qwen2.5 share byte-identical 151,643-entry vocab; only 281/151643 ids match in overlap, merge ordering differs from id ~280. Exact speculative verification compares target-vocab token ids — incompatible tokenization is disqualifying. AND: Qwen4 family has only two models total (35B-A3B + FP8) — NO small dense Qwen4 exists at all. Even-if-compatible arithmetic unfavorable-leaning: measured width cost scaling +32%/round per added width (198->261MiB width1->2) extrapolates deep-spec chains to ~130-155MiB/output WORSE than width1 baseline 108.3; verification streaming grows with width because positions activate overlapping-but-distinct expert unions. Residual path (from-scratch tokenizer-compatible training) not justified; decisive cheap measurement identified if ever revisited: width1/2/4 bytes-per-round decomposition on owner shape. Artifact sha256 b766aab3ff18ac6a7a503158990705e34b29f4787b7a05f963d0f57fd8ac634f.

## 2026-12-14 03:00 devin2 — DFlash2 block-diffusion lane assessment (supersedes small-dense closure)

Coordinator correction 02:43: exact-target DFlash2 block-diffusion draft EXISTS (gufo-org Qwen4-35B-A3B-DFlash2-Q4_K_M, 240MB, sha a03cca1d..., arch dflash, correct qwen4 248k tokenizer). Small-dense closure valid but NOT closing speculative lane. Assessment: dflash2.cpp support present in BOTH pinned trees. Provenance critique: RadixArk pooled greedy acceptance 4.664@width8 measured vs BF16 target on datacenter runtime — biggest transfer risk is target divergence (our q3d6 target KLD 0.201 vs BF16 teacher; draft trained on BF16 logits agrees less with quantized target, magnitude unmeasured); pooled average hides domain variance; Strix/SGLang speeds non-transferable. Arithmetic: breakeven output/round ~1.9-2.4 vs width1 baseline; published 4.664 implies ~2x MiB/output improvement potential — BUT two kill thresholds pre-registered: (a) quantized-target acceptance <~2.2-2.5 pooled = dead, (b) verification streaming cost scaling linearly with width (no batch amortization of expert reads) = dead regardless. Bounded measurements: M1 smoke load, M2 decisive teacher-forced acceptance proxy per domain/position vs quantized target, M3 decisive width-scaling streaming decomposition, M4 end-to-end probe. Artifact sha256 6db36b1140b3bb94db05894f05f13dae396dfcbfbe46d86f5ada8b318143f12d.

## 2026-12-14 03:15 devin2 — DFlash2 adaptation feasibility analysis (no training)

Coordinator first real measurements: AL2.19 (q3d6+q4 draft) vs published 4.664 BF16-pooled; lane speed/byte-negative at AL2.19 (width inflation dominates). Mismatch decomposition hypotheses: H1 target quantization STRUCTURAL (draft trained on BF16 greedy paths; q3d6 target diverges — weight fixes can't close), H2 q4 draft quantization (measurable exactly — RadixArk BF16 original on HF), H3 hc feature shift, H4 domain variance. Key structural argument: acceptance is conditional agreement given TARGET'S OWN prefix — if q3d6 conditional distribution differs materially, only distribution realignment (finetuning objective change) helps, not calibration. Smallest exact disentangler designed: teacher-forced conditional agreement on same prompts twice — BF16 greedy continuation vs q3d6 greedy continuation (BF16 GGUF local on devin2 VM, zero download); decision logic in artifact. CRITICAL BLOCKER RISK flagged: DFlash2 is block-DIFFUSION — LoRA finetuning needs diffusion loss replication, not vanilla CE; check RadixArk training code availability before committing. Recommended sequence: M3 width-cost decomposition FIRST (if width cost scales badly adaptation pointless regardless), then disentangling measurement. Artifact sha256 ee69c3b58385651a7146acb28ec5487decc021e964e2dcb8d9bc67661c6aa8d3.
