# Phase 10 — Agent4 Handoff

## Status

**Не рекомендуется full GPU rollout по умолчанию.** Phase10 failed predetermined intermediate gate: лучший physical equal-byte candidate `pvq_b8_k256_exact_fullgram` даёт только **12.20% validation output-error reduction** и **7.41% majority-unseen reduction**, ниже required **20%**. Этот handoff предназначен для cheap controlled falsification/bitwise runtime verification, если Agent4 уже имеет harness. Это не quality GO request.

## Compact artifacts

| artifact | bytes | SHA256 | purpose |
|---|---:|---|---|
| `EXACT_CODEC_TEST_VECTORS.npz` | 2,622,624 | `9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088` | exact codec rows/codebooks/Gram blocks/test vectors |
| `PHYSICAL_LAYOUT.json` | 1,629 | `2739f26fa624be6d6386a2cf53b5104b4d88ea669d24250f5e978d73f7c28dd3` | byte layout and totals |
| `VALUE_FUNCTIONAL_PARETO.csv` | 379,428 | `ba25b95a680a782cf6c6ad1616dba62ff770a5445283c9220e0965b362ffbebc` | local functional evidence |
| `METRIC_VECTOR_CODEBOOKS.csv` | 71,285 | `970ece8259161566f22379768a0a031c64afabb0b1e45392491a8b867cad3bfa` | vector codebook rate-distortion rows |
| `BINARY_METRIC_OPTIMIZATION.csv` | 177,342 | `56bde543e23d82de6629c337e448a7cb692d6832dbb6b43a6954d6a9e2ec4863` | binary candidate row evidence |

Hashes выше относятся к committed copies в `research/phase10/value_metric_ple/`. После любого regeneration обязан совпасть SHA256 test-vector artifact или mismatch должен быть объяснён изменением encoder.

## Test-vector coverage

`EXACT_CODEC_TEST_VECTORS.npz` содержит 128 deterministic rows:

- для каждого head 0..15: первые 4 calibration-observed rows и первые 4 validation-unseen rows;
- `original_bf16_bits`;
- binary metric signs/scale index/decoded reference;
- joint value+key λ0.1 signs/scale index/decoded reference;
- PVQ block8/K256 block indices/scale index/decoded reference;
- shared BF16 scale/shape codebooks as exact high-16-bit values;
- float32 value/key Gram blocks;
- two concatenated validation token positions (`token_positions` 0 and17) with token-major/head-minor original and quantized width2048 embedding bits for binary E, joint λ0.1 and PVQ.

Row ordering in the artifact is independent of token order. Physical row order in the model remains Phase8 order: token-major then head 0..15, heads 0..7 bigram and 8..15 trigram. Row hashing/addressing must use Phase8 `PLE_RUNTIME_SPEC.md`; do not invent a different row-id mapping.

## Exact decode semantics

BF16 rounding means IEEE754 float32 round-to-nearest-even truncated to high 16 bits.

### Binary sign/scale candidates

Per row payload is 17 bytes:

- bytes0..15 packed sign bits;
- byte16 uint8 scale index.

Packing rule: coefficient index `i` is bit `i % 8` of byte `i // 8`; bit=1 means `+1`, bit=0 means `-1`.

Decode:

```text
scale = scale_codebook[head][scale_index]       # BF16
sign[i] = +1 if bit(i%8, byte[i//8]) else -1
q[i] = BF16_ROUND(float32(scale) * float32(sign[i]))
```

`E` uses `binary_metric_scale_codebooks_bf16_bits`. Joint λ0.1 uses `joint_lambda_0p1_scale_codebooks_bf16_bits` and the joint sign payload. Both are fixed 17 bytes/row.

### PVQ block8/K256 candidate

Per row payload is 17 bytes:

- bytes0..15 are uint8 codeword indices for sixteen consecutive width-8 blocks;
- byte16 is uint8 scale index.

Decode:

```text
for block b in 0..15:
    shape[b*8:(b+1)*8] = shape_codebook[head,b,block_index[b],:]
shape entries are BF16
scale = scale_codebook[head][scale_index]
q = BF16_ROUND(float32(scale) * float32(shape))
```

Shared metadata exact size is 1,056,832 bytes: 1,048,576 shape codebook bytes + 8,192 scale codebook bytes + 64 header bytes. Nominal full-table total is **2,721,117,760 bytes**.

## Required pre-inference verification

Before any runtime/KLD experiment, verify without model inference:

1. artifact SHA256 equals `9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088`;
2. row IDs and heads match the Phase8 PLE row mapping for sample rows;
3. independent decode of binary E exactly reproduces `binary_metric_decoded_bf16_bits` for all128 rows;
4. independent decode of joint λ0.1 exactly reproduces `joint_lambda_0p1_decoded_bf16_bits`;
5. independent decode of PVQ exactly reproduces `pvq_b8_k256_decoded_bf16_bits`;
6. first mismatch must print row id, head, variant, coordinate, expected/actual bit pattern.

Only after all bitwise checks pass may a bounded runtime diagnostic use these codecs.

## Bounded runtime diagnostic policy

If Agent4 nevertheless performs cheap falsification:

- compare `pvq_b8_k256_exact_fullgram` against equal-byte optimized Scalar1/canonical Scalar1 under identical physical byte accounting;
- include binary metric `E` or joint λ0.1 only as secondary ablations;
- do not use teacher activations, validation usage statistics or document co-occurrence as inference features;
- do not retrain codebooks/adapters;
- precompute or offline encode only rows encountered in the bounded evaluation from their own original BF16 row values; count all shared codebooks/metadata;
- one row must keep one serialized code across all contexts;
- report mean/max domain KLD and perplexity exactly as in the controlled harness; local PLE output error is not sufficient for quality GO.

## Negative results that must not be reinterpreted as GO

- PVQ validation output mean `0.373953` vs optimized Scalar1 `0.425929`: **12.20% reduction**, below20% gate.
- PVQ majority-unseen output mean `0.398287` vs `0.430159`: **7.41% reduction**.
- PVQ truly unseen unique-row Value relL2 `0.569034` vs `0.602506`: **5.56% reduction**.
- PR34 independent reduced-precision Value diagnostic reduction: **7.91%**.
- Pure binary metric coding improves isolated Value error only~2.25% and worsens bounded full output error.

Therefore any downstream improvement, if measured, should be treated as unexpected falsification evidence requiring review, not as assumed quality validation.

This is not a quality GO request.
