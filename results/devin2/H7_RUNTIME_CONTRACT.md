# H7 Progressive-Width Runtime Contract (devin2 -> devin4/coordinator)

Status: QUALITY-SIDE LOCAL EVIDENCE ONLY. Downstream cascade/PPL/KLD UNMEASURED. No full conversion performed or implied.

## 1. Operation

Per token, per routed expert, layer-local:
1. Compute gate projection fully: g = x @ Wg^T (512 rows).
2. Compute channel importance: imp_j = |silu(g_j)| * ||Wd[:,j]||_2 (precomputed per-expert column norms, 512 fp32 values per expert — resident, negligible).
3. Select top-k channel indices S = argsort_desc(imp)[:k] (k in {256,320,384,448} operating points).
4. Compute up projection ONLY for rows in S: u_S = x @ Wu[S,:]^T.
5. h_S = silu(g_S) * u_S; y = h_S @ Wd[:,S]^T.
6. Mixture combine with norm_w router weights unchanged (p_e/sum_top8, exact runtime semantics).

Exactness note: this is NOT lossless — it is an approximation with measured local mixture error
(documented in h7_ksweep.json / h7k per-layer artifacts). No exactness claim is made.

## 2. Measured quality/cost frontier (real BF16 teacher activations, document-disjoint test)

Per-layer exact mixture test rel error, g-only progressive selection:

| layer | k256 (33.3% exp.save) | k320 (25%) | k384 (16.7%) | q3_K floor |
|---|---|---|---|---|
| 0  | 0.0077 | 0.0032 | 0.0010 | 0.0140 |
| 10 | 0.0651 | 0.0294 | 0.0094 | 0.0378 |
| 20 | 0.0699 | 0.0313 | 0.0099 | 0.0450 |
| 39 | 0.0169 | 0.0086 | 0.0031 | 0.0308 |

ALL FOUR layers: k320 error BELOW the layer's q3_K quantization error floor — width reduction at 25%
expert-traffic saving is quality-wise cheaper than the already-accepted quantization. Recommended
operating point k320; k384 for conservative.

Frequency-weighted execution bytes: width saving is UNIFORM across experts, so routing frequency
cancels exactly in relative terms — no frequency correction needed (unlike mixed-bit allocation).
Absolute: expert traffic share of total active = 412.5/2107.5 MiB/token (q3d6 ledger) = 19.6%.
Total active-traffic saving estimate: k256 6.5% / k320 4.9% / k384 3.3% per token, model-wide,
assuming all 40 layers behave like the measured 4 (middle layers 10/20 worst-case in sample).

## 3. Tensor layout requirements

RECOMMENDED: SEPARATE gate/up/down tensors per expert (or per-expert-sliceable fused layout).
- If gate_up is fused as [1024, 2048] per expert, rows 0..511 gate / 512..1023 up: selection applies to
  up rows offset by 512. Fused layout is workable but the gate half must be fully read regardless —
  NO additional cost since gate rows are all needed anyway; up rows benefit from row-skip.
- Wd layout [2048, 512]: column-skip on input dim. ggml quantization is row-blocked for k-quants —
  CRITICAL CONSTRAINT: q2/q3/q4_K blocks span 256 consecutive INPUT columns. Skipping individual
  columns is incompatible with block-wise packed reads unless the kernel decodes full blocks and masks.
  Two implementation tiers:
  Tier A (simple, partial saving): decode full blocks but skip FLOPs — saves compute not traffic.
  Tier B (full saving): channel indices restricted to block granularity (256-col blocks of down input
  = 2 blocks total at width 512) — selection becomes block-selection, coarser but traffic-real.
  RECOMMENDATION FOR PROTOTYPE: Tier A first for correctness validation; Tier B needs quantization-aware
  repacking or per-channel-group layouts. ALTERNATIVE: store experts in a layout with per-channel
  blocks (block = single channel) at small byte overhead — feasibility unmeasured.

## 4. Index/ordering/determinism

- Index tensor per token per expert: int16 indices k entries (max 512) — 2*k bytes per token per expert
  extra traffic (k320: 640 B vs saving ~28% of 1.35 MB expert ~380 KB — negligible).
- Ordering: selection indices must be sorted ascending for memory-coalesced gathers; determinism:
  argsort tie-breaking must be fixed (stable sort by channel index) — ties are rare with continuous
  activations but must be defined for bitwise reproducibility.
- The importance computation itself requires silu(g) — exact same silu as runtime (no approximation).
- Router/top8/norm_w ordering unchanged; width selection happens strictly AFTER expert selection.

## 5. Batching implications — MEASURED (h7_stability.json, layer 10)

CRITICAL FINDING: channel selection is highly token-specific. Pairwise Jaccard overlap of top-k sets
across tokens within the same expert: 0.38 (k256) / 0.49 (k320). Union of selected channels across a
batch saturates almost immediately:

| batch size | union frac k256 | union frac k320 |
|---|---|---|
| 1 | 0.50 | 0.625 |
| 8 | 0.964 | 0.992 |
| 32 | 1.00 | 1.00 |
| 128 | 1.00 | 1.00 |

CONSEQUENCE: batched serving with shared channel unions DESTROYS the saving at batch >= 8.
The saving is real ONLY for per-token execution: single-request latency-oriented decoding
(the primary acceptance target is 100+ tok/s single request) or per-token gather kernels even
under concurrency. The 10-concurrent-requests requirement does not force expert-level batching,
but any implementation that batches tokens through shared expert reads loses the benefit.


## 6. CPU prototype validation plan (before any downstream claim)

1. Patch ggml qwen4exp MoE path: full gate matmul, top-k selection, gathered up/down matmuls.
2. Validate local per-layer outputs vs this document's measured residuals on fixed captured rows
   (devin2 capture set, exact row hashes in corpus/TRUNC_MANIFEST.json).
3. Only then downstream PPL/KLD on converted candidate. NOT DONE yet — no conversion exists.

## 7. Cache/prefetch implications

- Expert width reduction makes per-expert reads smaller and irregular; NVMe read amplification at
  sub-page granularity must be checked: 4KB pages vs q3_K packed row sizes — a 320/512 channel gather
  reads non-contiguous rows; packed row size for up gate rows in q3_K superblocks means rows are NOT
  independently readable. THIS IS THE CENTRAL SYSTEMS RISK — see section 3 Tier A/B.
- Honest assessment: without a repacked layout, realistic traffic saving may be much smaller than
  theoretical. Quality-side evidence supports investing in the layout experiment, nothing more.
