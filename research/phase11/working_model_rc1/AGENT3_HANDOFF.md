# Agent3 handoff — Phase11

## Status

PR39 PVQ is the best available compact PLE codec artifact, but it is rejected for GPU rollout because the pre-registered intermediate gate failed: 12.20% validation output-error reduction <20%, majority-unseen reduction 7.41%.

Required before another GPU request:

1. materially larger heldout functional error reduction at equal physical bytes;
2. exact packed artifact + decoder semantics + SHA256;
3. calibration/validation/test separation;
4. downstream-aware metric aligned with Value residual requirements from Phase10;
5. no teacher activations or validation usage as inference features.

Phase10 showed Scalar1/PVQ-style Value corruption must be nearly eliminated, not merely reduced by about 5–12%.
