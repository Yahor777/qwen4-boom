# Phase 10 exactness tests

CPU-only model-free tests. Run:

```bash
python3 -m pytest experiments/phase10/dflash_integration -q
```

They test three separate claims:

1. greedy match verification is target-sequence equivalent independent of draft mistakes;
2. speculative rejection is distribution-preserving for any normalized proposal `q` actually used by the draft sampler, including a top-k-only support;
3. reporting raw/unnormalized scores instead of the actual normalized conditional sampling law breaks the identity. Thus upstream normalization is necessary; end-to-end integration still has to prove that the same float32 top-k probabilities are used for sampling and verification.
