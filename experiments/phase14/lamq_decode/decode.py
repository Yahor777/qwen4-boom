"""Decode LAMQ rtr expert tensors (layer packed safetensors) to original-basis float32, validated against BF16 upstream."""
import json, struct
import numpy as np


def load_safetensors(path):
    d = open(path, 'rb').read()
    hlen = struct.unpack('<Q', d[:8])[0]
    hdr = json.loads(d[8:8 + hlen])
    base = 8 + hlen
    dtmap = {'U8': np.uint8, 'I8': np.int8, 'I32': np.int32, 'F16': np.float16, 'F32': np.float32, 'BF16': np.uint16}
    out = {}
    for k, v in hdr.items():
        if k == '__metadata__':
            continue
        s, e = v['data_offsets']
        out[k] = np.frombuffer(d[base + s:base + e], dtype=dtmap[v['dtype']]).reshape(v['shape'])
    return out


def sylvester(n):
    H = np.ones((1, 1), dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def unpack_states_rowmajor(words, n_in, bits):
    """words: (rows, wpr) uint32 -> states (rows, n_in). Kernel semantics: group g at word offset (G-1-g)*bits,
    entry k at bit (31-k)*bits, 12-bit state."""
    rows, wpr = words.shape
    G = n_in // 32
    states = np.empty((rows, n_in), dtype=np.uint16)
    w64 = words.astype(np.uint64)
    for g in range(G):
        base = (G - 1 - g) * bits
        for k in range(32):
            bit = (31 - k) * bits
            wi, off = bit >> 5, bit & 31
            v = w64[:, base + wi] >> np.uint64(off)
            if off + 12 > 32 and base + wi + 1 < wpr:
                v |= w64[:, base + wi + 1] << np.uint64(32 - off)
            states[:, g * 32 + k] = (v & np.uint64(4095)).astype(np.uint16)
    return states


def decode_matrix(codes_i32, scales, values, n_in, bits, chunk_rows=512):
    """codes (rows, wpr) int32, scales (rows,), values (4096,) -> W_rot (rows, n_in) float32"""
    rows, wpr = codes_i32.shape
    words = np.ascontiguousarray(codes_i32).view(np.uint32).reshape(rows, wpr)
    W = np.empty((rows, n_in), dtype=np.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        st = unpack_states_rowmajor(words[r0:r1], n_in, bits)
        W[r0:r1] = values[st] * scales[r0:r1, None]
    return W


def rotation_matrix(n, signs):
    H = sylvester(n) / np.sqrt(n)
    return H * signs[None, :]
