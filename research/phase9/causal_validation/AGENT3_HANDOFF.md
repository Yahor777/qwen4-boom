# Agent3 handoff — PLE compression/representation

Классификация: MEASURED diagnostic oracle; causal arms не являются deployable storage format.

Decisive causal result на independent balanced corpus:

| arm | mean KL vs exact reference | interpretation |
|---|---:|---|
| exact K + exact V | `7.07e-08` | control pass |
| quantized K + exact V | `0.0185543` | key/gate corruption is nonzero but small |
| exact K + quantized V | `0.3771640` | almost all catastrophic Scalar1 damage |
| quantized K + quantized V | `0.3768425` | same as value-only |

Interpretation:

- Scalar1 failure is overwhelmingly value-path failure, not primarily routing/gating/key failure.
- Key-only effect is about `4.9%` of joint mean KL.
- Additive key+value approximation exceeds joint only by `0.0189` mean KL; interaction is small relative to value main effect, but not zero.
- Internal metrics: mean relative error exact-vs-Scalar1 embedding `0.600`, key projection `0.420`, value projection `0.562`. Despite large key error, final key-only damage is small; gate is nonlinear/saturating and cannot be inferred from local error magnitude alone.
- Gate dump exact-vs-quantized-key: mean absolute change `0.003307`, p99 `0.029470`, max `0.501947`; rare tail gate flips exist.
- Downstream layer11 router: key-only changes top1 at `5.11%` positions, value-only at `18.02%`, joint at `17.61%`; value-only mean top8 overlap `0.8459` vs key-only `0.9586`; expert-ID-aligned routing weight L1 mean is `0.3031` value-only vs `0.0796` key-only.

Artifacts:

- `compact_capture/ple_independent_compact_capture.npz`
- `PLE_CAUSAL_ABLATIONS.csv`
- `PLE_INTERNAL_METRICS.csv`
- `PLE_GATE_METRICS.json`
- `CAUSAL_ROUTER_CHANGES.csv/.npz` when present

What not to do:

1. Do not repeat PR30 mixed-rate sweeps; they remain NO-GO.
2. Do not tune row precision on validation/test frequencies.
3. Do not treat exact K/V oracle arms as deployable.
4. Do not claim one 512-token document per domain proves general domain behavior.

High-value representation hypothesis:

- protect value reconstruction nonlinearly rather than only increasing key/gate fidelity;
- measure downstream logits, not embedding MSE;
- any mixed allocation must be frozen from calibration-only data and validated on independent documents.

Blocked/not implemented:

- exact-gate-only and convolution-only oracle controls;
- position-exact gate alignment for two extra raw gate values;
- layers other than PLE layer1.
