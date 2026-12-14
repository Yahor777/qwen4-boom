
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
