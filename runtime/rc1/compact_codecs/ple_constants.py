"""Exact Qwen4 PLE row identity and BF16 helpers used by the diagnostic PLERC1 codecs."""

from __future__ import annotations

import numpy as np

MASK64 = (1 << 64) - 1
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_EOS_TOKEN_ID = 248044
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
PLE_HEAD_OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]
PLE_HEAD_VOCAB_SIZES = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]
VALID_ROW_END = PLE_HEAD_OFFSETS[-1] + PLE_HEAD_VOCAB_SIZES[-1]
TOTAL_ROWS = 160_003_584
WIDTH = 128


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + rounding_bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    y = bf16_round_np(np.asarray(x, dtype=np.float32)).astype(np.float32)
    return (y.view(np.uint32) >> 16).astype(np.uint16)


def bf16_from_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def ple_rows_for_tokens(tokens: list[int], eos: int = PLE_EOS_TOKEN_ID) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical global row ids [n_tokens,16] and pre-modulo mixed hashes [n_tokens,2]."""
    rows = np.empty((len(tokens), 16), dtype=np.int64)
    mixed_out = np.empty((len(tokens), 2), dtype=np.uint64)
    for i, tok in enumerate(tokens):
        ctx = [int(tok), eos, eos]
        cut = False
        for s in (1, 2):
            pos = i - s
            pred = tokens[pos] if pos >= 0 else -1
            cut = cut or pred < 0 or pred == eos
            ctx[s] = eos if cut else pred
        for n in (2, 3):
            mixed = (ctx[0] * PLE_MULTIPLIERS[0]) & MASK64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULTIPLIERS[j]) & MASK64
            base = (n - 2) * PLE_HEADS_PER_NGRAM
            mixed_out[i, n - 2] = mixed
            for g in range(PLE_HEADS_PER_NGRAM):
                h = base + g
                rows[i, h] = int(mixed % PLE_HEAD_VOCAB_SIZES[h]) + PLE_HEAD_OFFSETS[h]
    return rows, mixed_out
