# DECISION: lossless channel-unit repack feasibility для q3_K experts

Статус: **FAIL для quality-relevant k128+ как order-of-magnitude byte reduction; INCONCLUSIVE/LOW-VALUE для k64**. Это offline layout arithmetic поверх уже измеренных dynamic-selection данных, не runtime proof, не downstream quality proof и не RX570 result.

## Hypothesis

Если hidden-channel oracle качественно работает, можно переупаковать q3_K expert weights в channel units и читать только активные intermediate channels. Проверяемый вопрос не качество, а feasibility: даёт ли lossless repack реальную экономию bytes после (1) фактической scattered/coactivation структуры selections и (2) metadata cost независимых q3 units.

## Inputs and hashes

- Dynamic channel clustering: `results/boom_final/dynamic_sparse_experts/channel_layout_clustering_l10.json`, sha256 `5694c81ee8ba1035b65c318d2caaaa6897e5d464bc28b05d45ba79f859d7aef9`.
- Exact q3/direct-I/O layout constants: `results/boom_final/h7_q3k_directio_layout/h7_q3k_directio_layout.json`, sha256 `abc1917c9054005dabc4741ec23af00032571029e47b0ff674a91e91d2242647`.
- Mixture error context: `results/boom_final/dynamic_sparse_experts/dynamic_mixture_error_l10.json`, sha256 `665be6f1c726336b38282feaecd9702e5ad94b4c36ed2f7bde6ac2518bbb1ec2`.
- Production model inherited from H7 artifact: sha256 `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`.

Exact regeneration command:

```sh
python3 results/boom_final/expert_structure_screen/channel_unit_repack_feasibility/analyze_channel_unit_repack_feasibility.py
```

## Formula and layout facts

One full expert pair is `1,351,680 B`:

- fused gate+up: `901,120 B`, or `1,760 B` per intermediate channel because each channel needs one gate row and one up row;
- down: `450,560 B`, or `880 B` per intermediate input channel;
- total logical payload: `2,640 B` per intermediate channel.

q3_K packs 256 input values in 96 bytes of low+high bits. The remaining 14 bytes of each 110-byte superblock are compressed scales plus fp16 superblock scale. Therefore the current amortized cost per 16 input columns per down row is `6.875 B`, of which `6.0 B` is exact 3-bit payload and `0.875 B` is metadata.

A standalone exact independent 16-column unit must preserve at least:

- 16 x 3-bit integer codes: `6.0 B`;
- fp16 source superblock scale: `2.0 B`;
- 6-bit subgroup scale: `0.75 B` bit-packed lower bound.

Thus its minimum is `8.75 B` per 16 columns per down row, a `1.2727x` metadata/format factor for down. Since down is one third of the full expert pair, even a perfect independent-unit format raises expert-pair format cost by `1.0909x` before any read amplification. A 32-column unit amortizes the fp16 scale better (`1.0424x` pair format factor), but still fails on the measured scattering and is too coarse for meaningful fine-grained savings.

Effective logical byte ratio used here:

```text
ratio = measured_overfetch_ratio * (k / 512) * 1.0909
```

where `measured_overfetch_ratio` comes from actual layer10 dynamic selections after natural/frequency/coactivation channel permutation. The `1.055` physical hint is the measured merged-read 512B alignment amplification multiplier from the H7 artifact; it is only a hint, not a new measurement.

## Results

Best ordering is coactivation at 16-channel granularity:

| k | measured overfetch | logical ratio before format overhead | exact independent-unit logical ratio | with 512B alignment hint | decision |
|---:|---:|---:|---:|---:|---|
| 64 | 6.405 | 0.801 | **0.873** | **0.921** | small theoretical saving only |
| 128 | 3.874 | 0.969 | **1.057** | **1.115** | FAIL, no saving |
| 256 | 1.999 | 1.000 | **1.091** | **1.151** | FAIL, worse than full |

At k128, even after coactivation-aware permutation the oracle selections touch `30.99/32` 16-channel blocks. Break-even would require overfetch below `3.667`; measured is `3.874`, and that is before alignment and runtime overhead. At k256 essentially every block is touched.

k64 is the only case with positive arithmetic (`0.873` exact-unit logical ratio), but it is weak evidence for a speed lane:

- layerwise mixture relative error context is `0.423` for k64 versus `0.278` for k128 and `0.115` for k256;
- after the measured 512B alignment hint the ratio becomes about `0.921`, only `7.9%` expert-pair traffic reduction before runtime cost;
- routed experts are only part of total active scan, so model-wide effect is much smaller;
- k64 quality was not established as acceptable downstream.

## Interpretation

The blocker is not merely bit packing. The actual dynamic channel selections are scattered across almost all 16-column quantization groups even after frequency or coactivation permutation. Fine-grained independent units also lose q3_K scale compression, causing package/format overhead. These two effects cancel the nominal hidden-channel byte saving for k128+.

A lossless repack of the existing q3 weights therefore does **not** currently provide a viable order-of-magnitude streamed-expert byte reduction. A future lane would need a different mechanism, not a small runtime gather:

1. retraining/distillation that explicitly concentrates important channels into a few clustered groups while preserving downstream quality;
2. a different quality-separated quantization format designed for channel units, accepting that it is no longer the same q3 checkpoint;
3. oracle/predictor evidence for much smaller effective working sets than k128 without quality loss.

Until one of those exists, hidden-channel sparsity remains quality-side evidence, not implementable traffic reduction.

## Limitations

- Uses existing layer10 measurements over 4096 rows/32 experts, not a fresh full-model activation capture; layer0 hidden-oracle evidence may have different distributions.
- Does not implement conversion or runtime execution; it is a feasibility screen.
- Does not measure downstream quality. Mixture error is only local diagnostic context.
- Physical amplification is borrowed as a multiplier from the existing H7 merged-read probe, not remeasured here.
- No RX570/Windows inference.

## Decision

**FAIL_FOR_K128_PLUS / LOW_VALUE_INCONCLUSIVE_FOR_K64.** Do not invest in lossless channel-unit repacking of current q3 experts as an immediate speed lane. The next byte-reduction work should either target explicit clustered-channel retraining/quality-separated formats or a different expert-byte mechanism; hidden-channel gather/repack over current weights is not economically viable on the measured selection structure.
