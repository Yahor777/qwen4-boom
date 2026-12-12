# DECISION: repack Q4_K batch-invariance

PASS for the localized kernel hypothesis; INCONCLUSIVE for end-to-end MTP speedup. Recommendation: NEEDS_DOWNSTREAM_INTEGRATION behind default-off `GGML_CPU_REPACK_BATCH_INVARIANT`.

## Hypothesis

CPU_REPACK Q4_K uses GEMV for batch sizes 1-3 and GEMM for batch size >=4. Default GEMV defers float scale application until the end of each QK_K superblock, while GEMM applies float FMA per two-subblock group. Integer accumulation is exact, but float rounding order differs, so equal token prefixes diverge after chunk boundaries 1,2,3,5,17. Boundaries 4,8,16,32 use GEMM on both sides and remain exact.

## Evidence

- Isolated real `blk.0.attn_qkv_gate.weight` Q4_K bytes: default GEMV vs GEMM differs up to `6.10351562e-05`; fixed-order GEMV gives `0/128` mismatched columns for rows 0-3 at B4/B8/B16 on AVX512 and AVX2.
- Direct `llama_batch_ext` continuation: fixed configuration gives bitwise equality (`0/248320`) for boundaries 1,2,3,5,17; boundary 1 is also bitwise equal at NTH1, NTH8 and NTH12.
- Natural long prompts 704/743 tokens: without FA controls 0/2 exact (`firstdiff` 16/8); with tiled-FA and split-FA disabled 2/2 exact, reproduced in an independent repeat. Removing only the split-FA disable while keeping tiled-FA disabled gives 0/2 exact (`firstdiff` 4/2), so both FA controls are empirically required in this harness. This is positive evidence, not proof.
- AVX512 NTH12 short diagnostic: default decode 67.38 ms/token; repack-only 69.96 ms/token; exactdisable without FA controls 69.48 ms/token. Single cloud-VM diagnostic only. Long-context AVX2 diagnostic: default 75.14 ms/token, exactshort 69.84 ms/token, exactfull 122.46 ms/token, `GGML_CPU_USE_REF=1` 67.31 ms/token after a 768-token prefill; FA-disable cost is the main measured exactness penalty.

## Required exact environment

```sh
GGML_CPU_REPACK_BATCH_INVARIANT=1 \
GGML_CPU_DISABLE_TILED_MM=1 \
GGML_CPU_DISABLE_TILED_MMID=1 \
GGML_CPU_DISABLE_LLAMAFILE=1 \
GGML_CPU_DISABLE_TILED_FA=1 \
GGML_CPU_DISABLE_SPLIT_FA=1
```

## Hashes

- checkpoint sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`
- native server sha256: `f1c4441aec5914c31bc48dc7488dfb2616ff42d740b0826c2d389df6d572d71f`
- AVX2 server sha256: `e7e559821052bf3b9500f5eae0d0599d44ded668321737932cb9f08e411df152`
- patch sha256: `5cce0420194f237b93f00aacb72b0b15563966cb3f636bea7c42de704c3a3e2d`

## Byte ledger

Checkpoint file is 18,795,708,096 bytes. Test tensor is 14,155,776 bytes; kernel test uses 147,456 bytes of real weight data. No bytes/token, SSD traffic, target RAM/VRAM, or Ryzen/RX570 speed claim is made.

## Limitations

`GGML_CPU_USE_REF=1` alone fails direct boundaries 1 and 5 in this checkpoint (`248320/248320` mismatch); it does not control the CPU_REPACK GEMV/GEMM divergence. No integrated MTP exactness, sampling-distribution preservation, Vulkan validation, 128K validation, or target-hardware result. Split-FA/tiled-FA attribution is empirical, not closed. Other quantized repack kernels are untouched. `PASS` applies only to the measured repack reduction-order hypothesis.
