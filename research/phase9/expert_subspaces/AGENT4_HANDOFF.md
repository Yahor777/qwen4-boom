# Phase 9 Agent4 handoff

## Current handoff status

No GPU handoff is justified by the bounded CPU evidence in this branch.

The shared input-subspace oracle must first survive unquantized heldout evaluation at a physically feasible rank. If `DECISION.md` records STOP, downstream GPU evaluation would measure quantization noise on top of an already catastrophic input-information-loss error and would not isolate a useful effect.

## Position-aligned artifacts supplied for audit

`results/phase9/expert_subspaces/POSITION_ALIGNED_RESIDUALS.npz` contains compact float16 residuals with position metadata:

- `layer`, `expert`, `rank`, `token_row`, `split`, `domain`, `routing_weight`;
- expert value `-1` marks the bounded exact full-top8 layer-10 mixture probe;
- residuals are `reference BF16 expert output - shared-input-projected output` for the stated capture inputs.

These residuals are diagnostic only. They are not a validated train/test dataset for a deployable corrector because full representative top8 coverage remains limited and the base candidate failed the frozen oracle gate.

## What a future GPU agent must not assume

- Do not treat the local GGUF capture as a full-BF16 teacher forward.
- Do not use teacher outputs, exact residuals or future logits as deployable runtime inputs.
- Do not treat calibration PCA energy as quality evidence.
- Do not evaluate fake-quant floating weights alone; physical encode/decode and metadata must be included.
- Do not combine this MoE correction with PLE correction without labeling cross-layer interaction untested.

## Preconditions for any future bounded GPU evaluation

A future candidate should first show, on independent validation/test documents:

1. unquantized shared-input projection at a physically feasible rank has mean relative L2 near or below 0.05 and p90 near or below 0.10 for high-frequency and multilingual/math experts;
2. exact physical storage including shared bases, scales, indices and alignment remains within the provisional expert budget;
3. full-top8 mixture evaluation is measured over enough positions/domains to bound cancellation rather than extrapolated from independent expert errors;
4. correction coefficients use only runtime-available hidden states/routing weights and are fit without validation/test leakage.
