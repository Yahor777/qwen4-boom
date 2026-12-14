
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
