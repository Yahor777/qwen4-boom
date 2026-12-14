# Agent2 handoff — Phase11

## BLOCKER

No packed validated compact MoE candidate + recovery parameters are available for integrated evaluation. PR36 oracle ceiling failed; QMoE residual used by Agent4 is only a diagnostic replay artifact.

Required:

1. exact packed expert bytes, mapping, physical layout and SHA256;
2. reproducible decode semantics and test vectors;
3. heldout functional error before downstream evaluation;
4. recovery/adaptation parameters if any;
5. no subset-success claim as full E256/top8 model success.

Phase11 joint evidence shows compressed MoE plus compressed PLE remains catastrophic even when interaction is subadditive. A candidate must materially reduce component functional error, not rely on downstream compensation.
