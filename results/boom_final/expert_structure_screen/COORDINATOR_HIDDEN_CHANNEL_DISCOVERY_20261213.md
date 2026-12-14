# Coordinator hidden-channel oracle discovery (2026-12-13)

## Decision state

DISCOVERY ONLY, NOT QUALITY/BYTE/RUNTIME PROOF. This is the first plausible routed-expert payload-reduction mechanism after the negative closures for scalar lowbit requantization and router top-k reduction. It must not be treated as a usable implementation yet.

## Exact measurements

Layer0 production artifact screen on 1024 captured tokens and 8192 token-expert activations, using production q3_K expert weights dequantized offline and fixed captured `ffn_moe_in-0` inputs:

- Oracle activation-power capture mean: top448 0.999950; top384 0.999399; top320 0.997144; top256 0.990678; top192 0.974707; top128 0.936738; top64 0.838065.
- Median channels needed for activation power: 90% = 97/512; 95% = 145/512; 99% = 250/512.
- 99th-percentile channels needed: 90% = 151/512; 95% = 203/512; 99% = 306/512.
- Adjacent same-expert top128 overlap mean is only 0.34644 (random baseline for 128/512 is 0.25), so naive previous-token hidden-channel reuse is weak.
- Static channel selection frequencies are nearly uniform (min 0.2092, max 0.3262), so static pruning alone is not enough.

Interpretation: dynamic hidden-channel sparsity has a strong oracle upper bound, but exploiting it needs an input-conditioned predictor and probably block/clustered channel layout. It is not implied by the SVD screen: within-expert weights are not low-rank in weight space (90% energy needs about rank 377/512 for down and 624/1024 for fused gate_up in sampled experts).

## Required validation order

1. Quality worker: existing `QWEN_EXPERT_HIDDEN_TOPK` oracle downstream quality at hidden widths 448/384/320/256/192/128. If oracle quality collapses, close this lane.
2. If oracle quality passes, measure predictor feasibility: how accurately a low-cost input-conditioned predictor can identify the oracle top channels. Previous-token identity is insufficient.
3. Runtime worker: design byte-granular/cache-aware expert row/block fetch. Full-expert cache slots and contiguous payloads do not automatically realize this oracle.
4. Speed worker: only after quality and implementability gates, measure accepted-token economics.

No RELEASE_GO or owner-hardware inference is made.
