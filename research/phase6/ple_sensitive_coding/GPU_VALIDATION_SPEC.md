# Phase 5 frozen adapter export for GPU validation

Artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
SHA256: `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`
Bytes: 437724

Every array is stored as `uint16` high bits of the exact deployment BF16 tensor. To reconstruct:

```python
bits = array.astype(np.uint32) << 16
f32 = bits.view(np.float32)
```

Recommended first candidate: `embed_lowrank16_row`.

```python
corrected = quantized_embedding + (quantized_embedding @ v) @ u
```

Shapes: `v` `(2048,16)`, `u` `(16,2048)`. Both are BF16 deployment values. Apply correction independently to every token concatenated PLE embedding before `key_proj`/`value_proj`. Do not use validation for further tuning.

Negative/control exports are also included: `embed_lowrank16_out` and `lora4_affine`. Dense projection replacement is intentionally not exported because PR #19 classified it as memorization/overfitting control failure.

Detailed tensor hashes and training audit: `results/phase6/ple_sensitive_coding/PHASE5_ADAPTER_EXPORT_AUDIT.json`.
