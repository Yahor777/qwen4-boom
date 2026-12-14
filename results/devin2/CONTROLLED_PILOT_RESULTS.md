# Devin2 controlled pilot — real BF16 teacher, corrected methodology (2026-12-12)

worker_role: devin2_quality_compression | branch devin/boom-worker-quality-r1
data: 25,856 rows/layer real BF16 teacher capture (34 documents, 6 domains, document-disjoint
train 16,640 / val 4,608 / test 4,608 rows); runtime-exact router logits + norm_w weights validated
to fp32 rounding. Exact ggml q2_K/q3_K/q4_K packed bytes; quota 13 upgrades/17 downgrades, byte_err 0;
eligibility symmetric (>=32 train assignments), up/down lists mutually exclusive for ALL methods.

## Per-layer mixture relative squared error (test rows, lower better)

| layer | uniform q2 | uniform q3 (baseline bytes) | uniform q4 | mrca_fixed_greedy | independent | frequency | random median |
|-------|-----------|----------------------------|------------|-------------------|-------------|-----------|---------------|
| 0     | 0.0534    | 0.0140                     | 0.0032     | 0.0107            | 0.0107      | 0.0110    | (see json)    |
| 10    | 0.1461    | 0.0378                     | 0.0084     | 0.0291            | 0.0291      | 0.0278    | 0.0423        |
| 20    | 0.1754    | 0.0450                     | 0.0101     | 0.0331            | 0.0331      | 0.0314    |               |
| 39    | 0.1159    | 0.0308                     | 0.0070     | 0.0183            | 0.0183      | 0.0216    |               |

## Conclusions (local mixture objective, NOT downstream proof)

1. Mixed-bit allocation at exactly-equal bytes consistently beats uniform q3: test error reduction
   23% (l10) / 26% (l20) / 24% (l0) / 41% (l39). This is a real, reproducible same-byte improvement.
2. Exact marginal greedy (MRCA-fixed) == independent selection within noise on ALL 4 layers.
   The interaction-exploitation premise does not survive honest evaluation even with correct
   methodology and real BF16 data. Direction closed for bit-allocation.
3. Frequency control inconsistent: best on l10/l20, worst on l39. Not a reliable selection rule.
4. Train/val/test gaps small everywhere: allocation methods generalize; test degradation of
   legacy MRCA was a methodology artifact, not evidence of interaction structure.

## Negative results (falsification gates)

- H1 input-side Hadamard rotation of expert weights (amortized incoherence processing):
  weight-space error reduction only 1-6% across q2_K/q3_K/q4_K (h1_rotation_gate.json).
  ggml small-block scales already absorb local outliers. REJECTED at gate 1.
- H2 naive GPTQ per-expert rounding (uniform affine per-row grid): train-fit error 50-80x lower
  than independent control but heldout covariance eval degrades to val 0.02-0.14 / test up to 0.21
  (calibration-rank null-space overfitting; expert 192/224 catastrophic). Even at best heldout,
  b3 ~0.02-0.04 vs ggml q3_K 0.0142 at FEWER bytes-per-matrix but worse error — structured
  k-quants win. REJECTED in naive form; block-scaled variants untested.

## Reproduction

- capture: devin2 patch to pinned llama.cpp 59b716523 llama-imatrix (QWEN_CAP_DIR hook);
  validation: x@router^T vs dumped logits max err 5.2e-6; ids exact; norm weights exact 6e-8.
- scripts in runtime/boom_final/tools/devin2_*.py (mirror of /home/ubuntu/work/devin2 pipeline)
- machine-readable artifacts: pilot_select_results.json per layer, h1/h2 gate jsons, manifests.

## Update 2026-12-12 evening: frontier saturation (layer 10, same-bytes quota-matched)

Deeper mixes at EXACTLY uniform-q3 bytes keep improving:

| n4↑/n2↓ | bytes/expert-layer | test rel |
|---|---|---|
| 0/0 uniform q3 | 0.346 GB | 0.0378 |
| 13/17 | 0.346 | 0.0291 |
| 26/34 | 0.346 | 0.0256 |
| 39/51 | 0.346 | 0.0233 |
| 64up/0down (higher budget) | 0.373 | 0.0166 |

Gain monotone in mixing depth at fixed bytes; saturation point being measured (64/84, 90/118, 128/168 pending).

## H3 rejected: input subspace projection

Projecting expert inputs to rank-k PCA subspace (256-2048 wide) and back: at k=1536 (25% byte saving) error is 3.7x baseline — strictly dominated; rejected at gate without downstream cost.

## H2 update: GPTQ sign bug fixed, still rejected

After correcting error-propagation sign (validated on synthetic), GPTQ b3 achieves train-set improvement but heldout covariance evaluation collapses (null-space overfitting) and at honest byte accounting loses to ggml q3_K. Rejected; error-compensated rounding benefits real in principle, but simple per-expert GPTQ is not a winning hypothesis under downstream-evaluable metrics.

## Update 2: execution-byte Pareto (exact BF16 routing frequencies)

Coordinator catch confirmed and quantified on real capture data. Routed bytes/token per layer,
frequency-weighted from actual top8 assignments (document-disjoint test split):

- uniform q3 reference: 10,813,440 B/token all layers
- 13up/17down recipe: +5.0% (l0) to +7.2% (l20) routed bytes — package-byte equality was hiding execution cost
- deep mixes (39up/51down, same package bytes): +8.6% to +14.9% routed bytes

Equal-execution-byte comparison (mixed greedy vs uniform q2/q3/q4 chord, log-error interpolation):

| layer | best mixed-vs-chord ratio | verdict |
|---|---|---|
| 0 | 0.88-0.98x | mixed slightly wins |
| 10 | 1.02-1.7x | mixed LOSES to chord |
| 20 | 1.01-1.46x | mixed LOSES to chord |
| 39 | 0.69-0.78x | mixed wins 22-31% |

Conclusion: the package-byte mixed-bit win is substantially an execution-cost artifact on middle layers;
on the final layer the win survives honest accounting. Layer heterogeneity dominates. Allocation research
direction de-prioritized; execution-aware greedy (benefit per routed byte) tested — lands close to chord,
no free lunch. Positive path: improve error AT FIXED TYPE (activation-aware rounding) — H5 honest GPTQ
eval in progress.

## Update 3: activation-aware rounding honest evals (real mixture activations, not covariance proxies)

- H5 naive per-row affine GPTQ3: test rel 0.0997 vs q3_K 0.0378 — 2.6x WORSE. Per-row grid without grouping is encoding-crippled; not a fair GPTQ test. Superseded by H5b grouped test.
- H4 additive low-rank residual correction (rank 27 = q4-upgrade byte cost, GPU/CPU-trained on train rows only):
  corrections reduce error vs plain q3 in most experts, but error-reduction-per-byte is 0.12-1.0x of plain q4 upgrade
  (median ~0.4). REJECTED: at equal bytes, type upgrades dominate trained corrections in the PTQ regime.

## Update 4: grouped GPTQ honest result + strict-gate redirect

H5b grouped GPTQ3 (group=128, 3.25bpw, 5.5% fewer bytes than q3_K): test rel 0.0560 vs grouped-RTN control
0.0827 vs q3_K 0.0378. Error compensation is REAL (32% improvement over RTN at identical encoding) but
insufficient to overcome ggml k-quants' superblock encoding advantage at 3bpw. REJECTED at 3bpw.
Decisive strict-gate test moved to 2bpw territory (H5c): strict 1MB/token budget makes all >=3bpw work
irrelevant for the actual acceptance gate; only <=2.5bpw width512 or <=1.25bpw width256 points matter
(coordinator STRICT_STREAMING arithmetic).

## Update 5: H5c decisive at 2bpw + program-level conclusion

H5c grouped GPTQ2 (2.25bpw, 14% fewer bytes than q2_K): test rel 0.329 vs RTN2 control 0.491 vs q2_K 0.146.
Error compensation again real (~33% vs RTN) but k-quants dominate by 2.2x. FINAL: simple-grid error-compensated
rounding cannot beat ggml k-quants at any bitrate; the encoding itself (superblock nonlinear grids) is the
bottleneck. PTQ-allocation and PTQ-rounding research directions are exhausted with hard negatives.
Remaining candidates for the strict gate: (a) imatrix-weighted k-quants at fixed type (H6 running),
(b) width/architecture-level changes — outside PTQ, (c) genuinely trained methods (teacher-logit QAT) —
beyond PTQ scope and time.

## Update 6 FINAL: H6 imatrix-weighted k-quants — POSITIVE, production-transferable

Honest controlled eval (same type, same bytes, real BF16 teacher activations, train-only importance,
document-disjoint test). Corrected per-layer baselines:

| layer | q2 plain -> imatrix | q3 plain -> imatrix |
|---|---|---|
| 0 | 0.0534 -> 0.0357 (-33%) | 0.0140 -> 0.0112 (-20%) |
| 10 | 0.1461 -> 0.1042 (-29%) | 0.0378 -> 0.0324 (-14%) |
| 20 | 0.1754 -> 0.1257 (-28%) | 0.0450 -> 0.0386 (-14%) |
| 39 | 0.1159 -> 0.0658 (-43%) | 0.0308 -> 0.0233 (-24%) |

CRITICAL production-transfer control: GLOBAL imatrix (single importance vector per fused tensor,
exactly what llama-quantize applies) gives 28.0%/13.7% on l10 vs per-expert-conditional 28.7%/14.4% —
the win does NOT depend on per-expert importance. Conversion-ready.

Caveats: (1) production KarLex fallback already uses bf16-imatrix quantization — this is the first honest
magnitude measurement with proper controls, not a new capability; (2) even q3+imatrix remains far above
q4-plain error; imatrix shifts the frontier but does not close the strict-gate gap; (3) importance was
computed from BF16-teacher train rows — production imatrix uses quantized-model calibration, small
distribution shift possible.

## Session-level synthesis (all hypotheses)

| hypothesis | verdict | evidence |
|---|---|---|
| mixed-bit allocation (package bytes) | WIN but artifact | pareto_exec_l*.json |
| mixed-bit allocation (execution bytes) | layer-dependent: loses l10/l20, wins l39 | exec_bytes/pareto |
| MRCA exact-marginal vs independent | NULL (equal) | pilot_select per layer |
| H1 Hadamard rotation | REJECTED (1-6%) | h1_rotation_gate.json |
| H2/H5 GPTQ simple-grid 2/3bpw | REJECTED vs k-quants (2-2.6x worse) | h5b/h5c jsons |
| — but compensation vs RTN control | REAL ~32% at both bitrates | same |
| H3 input subspace projection | REJECTED (3.7x per byte) | h3 gate |
| H4 low-rank residual correction | REJECTED (median 0.43x q4-per-byte) | h4 json, 32 experts |
| H6 imatrix k-quants fixed-type | WIN 14-43%, production-transferable | h6 corrected json |

Direction for the strict 1MB/token gate: no PTQ-only method suffices. Execution-byte accounting kills
allocation games; encoding improvements (imatrix) help but are incremental. Remaining paths:
dynamic width/execution layout (bytes per read), or true teacher-logit QAT — both outside PTQ scope.

## Update 7: H7 dynamic-width channel selection — progressive revelation wins, prediction dead

Task: close oracle(0.0327 ref)-vs-probe(0.2346) gap at layer 10, k384/512 channels. My oracle reproduces
at 0.00086 (definition: per-token per-expert top-k by |h|*||wd_col||; discrepancy vs coordinator reference
to reconcile — possibly shared-vs-per-expert mask or different importance definition).

Exact mixture test rel error ladder (train-only fits, document-disjoint test):

| method | test rel | deployable cost |
|---|---|---|
| oracle (not deployable) | 0.00086 | — |
| **g-only progressive selection** | **0.00938** | **zero predictor cost; saves 16.7% expert exec bytes** |
| fullh progressive | 0.00086 | zero; saves 8.3% exec bytes |
| full linear probe (cost-ignored upper bound) | 0.07445 | NOT deployable (2048x512/expert) |
| bilinear low-rank r32/r64/r128 | 0.118 / 0.096 / 0.075 | r128 cost ~expert-up-reading scale |
| static per-expert channels | 0.10173 | zero |

KEY POSITIVE: progressive-revelation selection needs NO predictor: compute gate rows first, select top-k
by |silu(g)|*||wd_col||, then compute up rows and down cols ONLY for selected channels. Error 0.0094
(11x worse than oracle but 8-25x better than any predictor) at 16.7% expert execution-byte saving with
zero parameter cost. Two-stage refinement (g-select k1=448, h-reselect k2=384 before down) identified
as design, not yet measured.

KEY NEGATIVE (fast-reject satisfied): input-side prediction of channel importance is fundamentally weak —
importance_j = |silu(g_j)*u_j| depends on x only through the two scalars being predicted; low-rank input
approximation insufficient (top-32 PCA of x = 42% variance; rank scaling shows slow diminishing returns
0.118->0.075 at 4x cost). Even cost-ignored full linear probe reaches only 0.074 vs oracle 0.0009.
Direction: dynamic-width via input-prediction REJECTED; progressive-revelation execution is the only
viable form found, and it needs custom kernel support (per-token channel gather) — execution-layout work.

## Update 8 FINAL: progressive-selection width frontier (layer 10, exact test mixture rel)

| k/512 | g-only (saves (1-k/512)*2/3 expert bytes) | fullh (saves (1-k/512)*1/3) |
|---|---|---|
| 128 | 0.2005 | 0.0696 |
| 256 | 0.0651 (33.3% saving) | 0.0118 |
| 320 | 0.0294 (25% saving) | 0.0038 |
| 384 | 0.0094 (16.7% saving) | 0.0009 |
| 448 | 0.0013 | 0.0001 |

Operating-point significance: g-only k320 error 0.029 is BELOW the q3_K quantization error floor (0.038)
at the same layer — width reduction is quality-wise cheaper than the quantization already accepted.
But: needs per-token dynamic channel gather in kernels; benefit is execution-traffic only, package bytes
unchanged; cascade/downstream effects unmeasured (local objective only).
