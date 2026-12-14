# FWHT4 compressed-KV packing specification (canonical for future integration)

Per vector of dim D (multiple of 128), blocks of 128 elements:
- for each block: 16 uint32 words of packed indices + 1 uint32 fp32 scale bits = 17 words (68 bytes)
- element i in block: word `i//8`, nibble position `(i%8)*4` bits, low nibble first within word
- index = position in Lloyd-Max 4-bit Gaussian codebook (16 centroids), RMS scale per block fp32
- vector stride: `n_blocks * 17` words; buffer is uint32-addressable, Vulkan 1.0 core compatible

Query rotation: orthonormal self-inverse FWHT once per token per head (pure adds/subtracts, no multiplies).

Hot loop math: `score = sum_i qrot[i] * (lm4[idx[i]] * scale)` — no FWHT in the decode loop at all;
keys remain in the rotated domain end to end.

Bytes per attention vector at dim 256: 2 blocks x 68 = 136 B vs 512 B fp16 (3.76x).
Packing roundtrip verified bit-exact against the numpy harness (`fwht_validate.py`) on 2026-12-14.
Shader implementing this spec: `fwht_attn_score.comp` (compiles to valid SPIR-V, glslangValidator).
