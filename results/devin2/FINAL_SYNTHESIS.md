# Qwen4-Boom Quality Lane — Final Evidence Synthesis (Devin2, 2026-12-13)

Scope: BF16 quality and compressed-execution evidence for the Qwen4-Boom program.
All measurements reduced-forward comparative unless noted; pinned older llama.cpp build caveat —
current integration runtime additionally executes indexer/QSA tensors (coordinator note 2026-12-12).
Nothing here is RX570/Windows target evidence. Locked test docs never touched.

## 1. The three independent walls (strict simultaneous gates impossible)

### Wall A — representation-independent traffic floor (proof-grade)
Reading 8-of-256 experts per layer x 40 layers at even a perfect 1bit/weight encoding
costs 125.8 MB/token — 126x the entire strict SSD budget at 100 tok/s — before dense/attention/KV/PLE bytes.
No quantizer, codebook, or weight representation can close this gap: it is a read-volume property
of the 256-expert/2048-wide MoE topology, not a coding-efficiency property.
Evidence: REPRESENTATION_TRAFFIC_FLOOR.json. Belady clairvoyant caching (unreachable oracle):
best 15.8 MB/token at 4GiB cache — still 16x over, and 4GiB already violates the RAM gate.
Evidence: BLOCK_AMORTIZATION_ORACLE.json.

### Wall B — package arithmetic (measured, near-proof)
Production UD-Q3_K_XL alone is 30.87GB — 154% of the 20GB complete-package decimal gate, before mmproj.
Component census (exact GGUF tensor bytes): routed experts 16.59GB, PLE 11.52GB, attention 1.32, rest 2.7.
- PLE (n-gram hash embeddings, 160M rows x 128 contiguous) cannot go below ~4.5bpw: 128-wide rows
  structurally exclude all sub-4bpw k-quants (verified empirically).
- PLE is load-bearing: full in-place ablation degrades paired teacher-KLD 31-37x across en/pl/json.
- mmproj vision adds 0.90GB.
Non-expert floor ~15.1GB => experts must fit in <=4.9GB = 3.4x compression beyond production q3-class,
where quality already measurably fails. Evidence: PACKAGE_COMPONENT_LEDGER.json, PACKAGE_FLOOR_EVIDENCE.json,
PLE_ABLATION_SENSITIVITY.json, PLE_ACCESS_FREQUENCY.json.

### Wall C — persistent-state memory (coordinator measurement, cited)
128K context persistent state = 3023 MiB per request (KV 2560 + indexer 400 + recurrent 63) before weights/runtime.
10 concurrent active requests at 128K = ~30GB states alone — RAM 2GiB gate structurally impossible
for the concurrency x context combination regardless of model compression.
Source: coordinator devin-b65086b29bd3431281d9f0fe5306f031 measured artifact.

## 2. Measured quality status of real candidates (paired teacher-KLD, same runtime)

| candidate | package | teacher KLD | verdict vs noninferiority |
|---|---|---|---|
| active q3d6-hybrid (integration) | 19.76GB fits gate | 0.2178 mean, same-top 85.1% (coordinator measurement) | FAIL — far from noninferior |
| KLX-IQ1_S legacy control | 19.29GB fits gate | 0.30-0.42 english, 2.5-6.8x worse than UD-Q3 across 8 docs (this lane) | FAIL worse |
| UD-Q3_K_XL production | 30.87GB over gate | 0.004-0.088 by domain (this lane, replicated val+train) | best quality, but package+traffic impossible |

Domain heterogeneity replicated: math/json robust (0.004-0.018 UD-Q3), en/code/ru/pl degraded (0.054-0.081).
Low-resource languages degrade most — rare-tail structure confirmed downstream, 24x spread.
Evidence: PAIRED_QUALITY_MATRIX.json, FALLBACK_CANDIDATE_QUALITY.json, PRODUCTION_DOMAIN_TAILS.json.

## 3. Why no improvement direction exists (all closed with controls)

Quality-at-fixed-package improvement attempts, all measured with exact packed bytes and downstream or local controls:
- H6 imatrix calibration: real gains, ALREADY in production — production is the effective floor
- H7-H9 progressive width broadening: validated downstream but traffic-costly — wrong direction for speed
- H10-H14 correction families (affine, sb-gain, SVD low-rank, cross-layer): all null vs random controls downstream
- H15 route-reassignment: oracle substitution WORSE than null (1.2x) — expert outputs mutually irreplaceable
- H16-H17 cache/escape oracle bounds: impossible even clairvoyantly
- H18 student-state-trained lowrank: local pairing-specific gain, downstream exactly null vs random
- H19-H20 type allocation: frequency allocation is a package tool that INVERTS active traffic (+24%);
  production imatrix already captures the entire allocation win for free (0.1303 vs 0.1299)
- H21 calibration objective: downstream-aware weighting identical to ordinary imatrix, both lose to production
- H22 corpus matching: irrelevant; production unbeatable at this scale
- H23 state realignment: drift real but 98-99.6% input-dependent high-rank — no correctable structure exists
Quantization noise in this model is unstructured, input-dependent, high-rank in every measurable projection
(weights, activations, hidden states). This is a property of the model, not a limitation of methods.

## 4. Positive functional evidence
- Vision runtime functional: llama-mtmd-cli + mmproj-BF16 + compressed weights accurately described test image.
  Vision quality comparison unmeasured. Evidence: VISION_EVIDENCE_BOUNDARY.json.
- Production-class conversion (UD-Q3_K_XL) is a real working artifact at 30.87GB for unconstrained-package use.

## 5. Honest final gate status (strict simultaneous gates)
- MODEL_SIZE20: attainable only with unacceptable quality (measured)
- RAM2: impossible (states wall + any runtime)
- VRAM3/CPU2/SSD100: impossible (traffic floor, representation-independent)
- SPEED100: unreachable given traffic floor; accepted-token speculative path unverified (MTP unexecuted in this runtime)
- QUALITY noninferior: fails measured for every package-fitting candidate
- VISION: functional yes, quality unmeasured
- CONTEXT128K-1M x PARALLEL10: memory-impossible
- OFFLINE/RUNNABLE: yes for uncompressed-resource-unconstrained configurations
Exact per-gate machine-readable status: FINAL_GATES_STATUS.json.

## 6. What would change the verdict
Only architectural transformation of the read topology (shared computation across experts,
dense activation reduction, or a genuinely different sparse architecture) can move the traffic floor.
No evidence in this program supports any such transformation preserving BF16 quality at acceptable cost;
the closest measured structures (expert output redundancy, weight sharing, low-rank structure) are absent.

## Reproducibility
All scripts in results/devin2/scripts/, artifacts in results/devin2/cascade/, handoff ledger in
quality_candidate_handoff.json (h1-h24), exact GGUF sha256 pinned, corpus splits frozen in corpus/TRUNC_MANIFEST.json.


## Post-synthesis replication (03:20 Warsaw) — ACTIVE candidate independently verified

- Downloaded release boom-final-20261212-c (13 parts), sha256 exact match to manifest
- Artifact requires patched runtime (custom per_layer_token_embd.packed); stock pinned llama.cpp cannot load it — patched runtime from release patches builds clean
- BF16 teacher logits recomputed on same patched runtime; paired KLD:
  hybrid active candidate mean 0.2533 (en 0.426 / json 0.010 / pl 0.359 / ru 0.217) vs UD-Q3 control mean 0.0586 — active candidate is 4.3x worse than production-quality compression on identical runtime/teacher/docs
- Coordinator's teacher-KLD claim (0.218) replicated as consistent — QUALITY_ORIGINAL_NONINFERIOR gate independently confirmed FAIL for the active candidate
- CORRECTION: trunk layers 0-39 execute indexer/QSA/hc in both runtimes; only blk.40 MTP/nextn is unused. Prior reduced-forward caveat was overgeneralized — all prior teacher/student comparisons were full-trunk. Evidence strengthened.
