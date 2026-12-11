# Phase 12 — bounded PLE codec specification

## Canonical row model

Physical PLE rows are width128 BF16 values. A token uses16 rows/heads, concatenated to width2048. Head-local table sizes are the canonical `PLE_HEAD_VOCAB_SIZES`; row-id hashing/collision behaviour is the pre-existing Qwen PLE addressing semantics and is not changed by any codec here. Downstream exact evaluation must use key projection, grouped RMSNorm gate, sigmoid/signed-square-root gate semantics and causal depthwise convolution from the Phase9/Phase11 reference; `ple_out` is only the PLE delta.

## scalar_lloyd{1,2,3,4}_rms diagnostic control format

Per row:

1. compute RMS scale `sqrt(mean(x^2)+1e-20)` in float32;
2. round scale to BF16 round-to-nearest-even and store its16 bits little-endian in payload bytes0..1;
3. normalize `x/scale` and choose the nearest frozen Lloyd center using midpoint boundaries;
4. bit-pack indices little-endian after the scale;
5. decode as BF16-round(`center[idx] * scale`).

Frozen centers are in `results/phase2/ngram_quantization_screen.json` during experiments and reproduced through `experiments/phase12/ple_quality/ple_codecs.py`. `SCALAR2_CONTROL_TEST_VECTORS.npz` is the exact handoff vector set.

## GGUF-compatible references

- Q8_0: independent32-value blocks; fp16 scale `amax/127`; signed int8 round-away-from-zero; row payload136 bytes.
- Q4_0: independent32-value blocks; fp16 scale `max/-8`; packed low/high nibbles with the llama.cpp ordering; row payload72 bytes.
- IQ4_NL: nonlinear lattice `[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`, independent32-value blocks and fp16 scale; row payload72 bytes. The Python implementation follows llama.cpp scale-search semantics but is a numerical reference, not bit-certified against the C implementation.

## PVQ17 production candidate

Uniform PVQ17 uses the Phase11 PLENC1-compatible direct layout, exact deterministic encoder/builder and BF16 codebooks. Use `research/phase11/working_model_rc1/FORMAT_SPEC.md`, `ple_rc1_format.py`, `streaming_encoder.py`, `streaming_builder.py` and `PLE_RC1_TEST_VECTORS.npz`. It is the only production-format candidate here; scalar/GGUF rows in this phase are diagnostic/evaluation references unless Agent1 chooses standard GGUF despite the size penalty.
