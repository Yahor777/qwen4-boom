# Devin2 Quality Evidence Synthesis — Qwen4-Boom overnight mission
Status: DRAFT-in-progress, final by 07:00 Warsaw. Worker: devin2 (quality/BF16 lane). All artifacts in results/devin2/cascade/ with hashes; branch devin/boom-worker-quality-r1.

## Decisive program-level negative (proof-grade)

**Strict simultaneous gates are information-theoretically impossible for Qwen4-35B-A3B topology** (REPRESENTATION_TRAFFIC_FLOOR.json):
- expert params read/token = 8×40 × 3.1M ≈ 1.01B params; even perfect 1bpw entropy coding = 125.8MB/token — 126x the 1MB/token physical SSD budget, BEFORE dense/PLE/KV/vision bytes
- no weight representation, codebook, or quantizer of any kind can close this: the gap is read VOLUME, not coding efficiency
- the only degrees of freedom (params-read-per-token reduction, cache hit rate) independently measured dead:
  - topK reduction: catastrophic quality before traffic relevance (top4 = 6.3x entire quant noise budget for 2x saving)
  - width: structurally capped ~1.3x, broad application +34-94% teacher-KLD
  - expert dropping/rerouting: oracle substitution worse than null (1.2x) — outputs mutually non-substitutable
  - Belady clairvoyant cache: 15.8-134MB/token depending on capacity — 16-134x over even unrealistically
  - block amortization: sharing caps far above budget at plausible block sizes

## Positive evidence (quality improvement at fixed package — intermediate, not final PASS)

- H6: imatrix k-quants give 14-43% local error reduction at zero bytes — production already exploits
- production UD-Q3_K_XL is the effective quality floor: local mixture error 0.130 at L10 (plain q3 0.199, plain q4 0.094) — imatrix calibration already captures allocation/calibration-objective gains (H20/H21 controls)
- production downstream: teacher-KLD 0.0237 (val3), domain tails measured: 24x heterogeneity, polish/russian/code worst (0.06-0.09)

## Closed directions with controls (do not repeat)

H1 rotation, H3 projection, H4/H14 low-rank capacity (spectrally flat experts, independent-SVD r64 error 68%), H5 GPTQ all variants, H10 affine corrections downstream-null, H13 sb-gain 2%, H18 student-state-trained lowrank downstream-null vs random control, H19/H20 frequency allocation (package-only tool, loses per active byte; production already captures), H21 calibration objective (downstream-weighting == ordinary, both below production), cross-expert sharing absent (max cosine 0.004), structural merging dead.

## Late-night closures (H21-H23)

- H21 calibration objective: downstream/router-weighted == ordinary activation imatrix (0.1446/0.1449), both lose to production 0.1303 despite per-expert advantage — closed
- H22 corpus-matched imatrix: domain-matching irrelevant (0.1471 vs 0.1477 english-only), imatrix itself matters (−20%), production unbeatable — closed; residual production gap is corpus scale/pipeline, yields parity at best
- H23 state realignment: student-teacher drift compounds 5%→22% with depth BUT 98-99.6% input-dependent and high-rank (top8 SV 3-15%) — no correction structure exists in state space either — closed
- ARCHITECTURE_INVENTORY: no vision tensors in any shard (vision gate untestable); llama.cpp reduced-forward boundary documented program-wide
- REPRESENTATION_TRAFFIC_FLOOR: proof-grade impossibility consolidated
- PRODUCTION_DOMAIN_TAILS: 24x downstream heterogeneity, replication batch on train-domain docs in progress

## Conclusion of quality lane

Every quality-improvement direction at fixed package is either already-exploited-by-production or measurably dead with controls. Production UD-Q3_K_XL-class weights are both the practical floor and ceiling of available quality-at-package. Strict simultaneous gates impossible at proof level (traffic floor). Remaining deliverable value: verification harness for integration candidates, honest gate status, synthesis.

## Honest unverified/for-others

- Q3D6/hybrid production baseline not locally available — comparisons used UD-Q3_K_XL
- downstream effect of any repackaging requires full conversion; no conversion performed post-H20 negative
- vision/MTP components untouched in quality lane


## Overnight additions (2026-12-13, 00:00-01:30 Warsaw)

### Package-level impossibility (new independent wall)
- Production UD-Q3_K_XL is 30.87GB — itself 54% over the 20GB complete package gate before vision (+0.90GB mmproj)
- Component census: routed experts 16.59GB / PLE 11.52GB / attention 1.32 / other 2.7
- PLE (n-gram hash embeddings, layer 1, 160M rows x 128) is structurally stuck >=4.5bpw: 128-wide contiguous rows block all sub-4bpw k-quants (verified: q2_K roundtrip produces garbage at this granularity)
- PLE is LOAD-BEARING: in-place full ablation degrades paired KLD 31-37x across en/pl/json — the 11.5GB is not removable
- Non-expert package floor ~15.1GB (PLE + dense + mmproj) => expert budget <=4.9GB = 3.4x beyond production compression — quality already fails at production level. Strict package+quality combination is impossible independent of the traffic floor.

### Vision evidence boundary REVISED
- Vision is a separate mmproj artifact (mmproj-BF16 902MB, clip arch, qwen-vl style); runtime VERIFIED functional: llama-mtmd-cli accurately described a test image with compressed UD-Q3 weights
- Vision quality compressed-vs-bf16 unmeasured (no vision benchmark); functional path confirmed

### Integration fallback verification (in progress)
- PR65 fallback candidate KarLexAI KLX-IQ1_S (19.3GB payload) has NO quality measurement vs BF16 teacher in integration artifacts — paired KLD measurement running on this lane's harness, results in cascade/FALLBACK_CANDIDATE_QUALITY.json when complete

### Replication-confirmed quality matrix
- PAIRED_QUALITY_MATRIX.json: 6 domains x val+train, paired KLD, uniform ctx256 runtime, reduced-vs-reduced labels. math/json robust (0.004-0.018), en/code/ru/pl degraded (0.054-0.081) — heterogeneity replicated across disjoint docs
