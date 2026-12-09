# Agent4 handoff — Phase 7 variable-rate PLE candidates

Frozen adapter artifact:

- Path in this branch: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
- URL after push: https://github.com/Yahor777/qwen4-boom/blob/devin/phase7-ple-variable-rate/results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz
- SHA256: `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`
- Exact deployment dtype: BF16 bit arrays stored as uint16; reconstruct with `(array.astype(np.uint32) << 16).view(np.float32)`.
- Existing detailed specification: `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`

Recommended validation candidates:

1. `combined_frequency_sensitivity`, 7% Scalar2 rows — fits QMoE multimodal PLE budget (~3.090 GB).
2. `combined_frequency_sensitivity`, 10% Scalar2 rows — fits Phase6-VQ text PLE budget (~3.173 GB).
3. `combined_frequency_sensitivity`, 42% Scalar2 rows — fits QMoE text PLE budget (~3.993 GB).
4. `oracle_encoding_projection` at the same fractions as a tail-robust encoding/projection control: it is not a validation-frequency oracle, but at 42% it improves worst-domain/unseen relative to combined.
5. Controls: Scalar1, full Scalar2 diagnostic, random allocation at equal nominal fraction, and frozen-rank16 ablation. Do not treat uniform frozen rank16 as default: Phase 7 shows it can overcorrect mixed-rate/Scalar2 noise.

End-to-end KLD/PPL/top-agreement remain unmeasured and must not be claimed from Phase 7 local results.
