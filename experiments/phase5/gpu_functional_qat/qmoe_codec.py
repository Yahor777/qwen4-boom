#!/usr/bin/env python3
"""Exact Python/ctypes implementation of the public QMoE static dictionary coding.

The dictionary generation mirrors IST-DASLab/qmoe sub1.py at commit
9110baa9466f2a7d8590e3c5dc3a5e11f7446604. Encoding is greedy longest-prefix over
base-3 pairs, matching Sub1PreparePack.
"""
import ctypes, heapq, os, subprocess
from pathlib import Path
import numpy as np

COUNT = 2 ** 16
ZEROS = 0.885
ROOT = Path(__file__).resolve().parent
CPP = ROOT / "qmoe_encoder.cpp"
SO = ROOT / "qmoe_encoder.so"


def build_dictionary(zeros=ZEROS):
    base = [zeros] + [(1 - zeros) / 2] * 2
    pair_probs = []
    def gen(prob, count):
        if count == 0:
            pair_probs.append(prob)
        else:
            for p in base:
                gen(prob * p, count - 1)
    gen(1.0, 2)
    probs = pair_probs
    res = []
    pq = [(-1.0, [])]
    while len(res) < COUNT:
        top = heapq.heappop(pq)
        if top[0] != -1.0:
            res.append(top)
        if len(top[1]) == 14:
            continue
        for i in range(len(probs)):
            heapq.heappush(pq, (top[0] * probs[i], top[1] + [i]))

    def trie_add(trie, seq, idx, i=0):
        if i == len(seq):
            trie[-1] = idx
        else:
            trie[seq[i]] = trie_add(trie.get(seq[i], {}), seq, idx, i + 1)
        return trie

    trie = {}
    for i, r in enumerate(res):
        trie = trie_add(trie, r[1], i)
    trie_arr = [[-1] * len(probs) for _ in range(COUNT + 1)]
    def make_trie_arr(node):
        idx = node.get(-1, COUNT)
        for i in node:
            if i != -1:
                trie_arr[idx][i] = node[i][-1]
                make_trie_arr(node[i])
    make_trie_arr(trie)
    sequences = [r[1] for r in res]
    return sequences, np.array(trie_arr, dtype=np.int32)


def compile_encoder():
    if SO.exists() and SO.stat().st_mtime >= CPP.stat().st_mtime:
        return
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", str(CPP), "-o", str(SO)], check=True)


def encoder_lib():
    compile_encoder()
    lib = ctypes.CDLL(str(SO))
    lib.encode_rows.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    lib.encode_rows.restype = ctypes.c_int
    return lib


def encode_matrix(codes01, trie_arr):
    """Encode uint8 rows with symbols 0,1,2. Returns concatenated uint16 codes and row lengths."""
    lib = encoder_lib()
    arr = np.ascontiguousarray(codes01, dtype=np.uint8)
    rows, cols = arr.shape
    if cols % 2:
        raise ValueError("QMoE pair coding requires even row width")
    maxout = rows * (cols // 2 + 2)
    out = np.zeros(maxout, dtype=np.uint16)
    lens = np.zeros(rows, dtype=np.int32)
    trie = np.ascontiguousarray(trie_arr, dtype=np.int32)
    rc = lib.encode_rows(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rows, cols,
        trie.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), maxout,
    )
    if rc < 0:
        raise RuntimeError(f"encoder overflow or failure {rc}")
    total = int(lens.sum())
    return out[:total].copy(), lens


def decode_sequence_indexes(indexes, sequences, width):
    vals = []
    for idx in indexes:
        for pair in sequences[int(idx)]:
            vals.extend([pair % 3, pair // 3])
    return np.array(vals[:width], dtype=np.uint8)


def physical_bits(payload_codes, rows, cols, dictionary_bits=2 * COUNT * 32, experts_in_scope=256, header_bytes=4096):
    payload = int(16 * payload_codes)
    offsets = int(32 * (rows + 1))
    scales = int(32 * rows)
    amortized_dict = int((dictionary_bits + experts_in_scope - 1) // experts_in_scope)
    header = int(8 * header_bytes / experts_in_scope)
    return {
        "payload_bits": payload,
        "row_offset_bits": offsets,
        "scale_minmax_bits": scales,
        "amortized_dictionary_bits": amortized_dict,
        "amortized_header_bits": header,
        "total_bits": payload + offsets + scales + amortized_dict + header,
    }
