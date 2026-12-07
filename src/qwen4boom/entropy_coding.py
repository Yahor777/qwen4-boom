"""Small exact Huffman codec for uint16 symbols.

This is a research reference implementation, not a production entropy coder.  It
uses a simple 65,536-byte code-length table so encoded-size accounting includes
an explicit metadata cost.
"""

from __future__ import annotations

import heapq
import struct
from dataclasses import dataclass

import numpy as np

ALPHABET = 65536
HEADER_BYTES = 16


@dataclass
class HuffmanTable:
    lengths: list[int]
    codes: list[tuple[int, int]]  # symbol -> (code, length), MSB-first
    used_symbols: int
    max_length: int


def build_huffman_table(data: bytes) -> HuffmanTable:
    vals = np.frombuffer(data, dtype="<u2")
    counts = np.bincount(vals, minlength=ALPHABET)
    heap = []
    seq = 0
    for sym, count in enumerate(counts):
        if count:
            heap.append((int(count), seq, (int(sym),)))
            seq += 1
    lengths = [0] * ALPHABET
    if not heap:
        return HuffmanTable(lengths, [(0, 0)] * ALPHABET, 0, 0)
    if len(heap) == 1:
        lengths[heap[0][2][0]] = 1
    else:
        heapq.heapify(heap)
        while len(heap) > 1:
            w1, _, s1 = heapq.heappop(heap)
            w2, _, s2 = heapq.heappop(heap)
            for sym in s1 + s2:
                lengths[sym] += 1
            heapq.heappush(heap, (w1 + w2, seq, s1 + s2))
            seq += 1
    used = [(sym, length) for sym, length in enumerate(lengths) if length]
    used.sort(key=lambda x: (x[1], x[0]))
    codes = [(0, 0)] * ALPHABET
    code = 0
    previous_len = 0
    for sym, length in used:
        code <<= length - previous_len
        codes[sym] = (code, length)
        code += 1
        previous_len = length
    return HuffmanTable(lengths, codes, len(used), max((x[1] for x in used), default=0))


def encode_u16_huffman(data: bytes) -> bytes:
    if len(data) % 2:
        raise ValueError("u16 Huffman input must have even length")
    vals = np.frombuffer(data, dtype="<u2")
    table = build_huffman_table(data)
    out = bytearray()
    bitbuf = 0
    bitcount = 0
    for sym in vals:
        code, length = table.codes[int(sym)]
        bitbuf = (bitbuf << length) | code
        bitcount += length
        while bitcount >= 8:
            shift = bitcount - 8
            out.append((bitbuf >> shift) & 0xFF)
            bitbuf &= (1 << shift) - 1
            bitcount -= 8
    padding = 0
    if bitcount:
        padding = 8 - bitcount
        out.append((bitbuf << padding) & 0xFF)
    lengths_bytes = bytes(table.lengths)
    header = struct.pack("<4sBB2xQ", b"QHUF", 1, padding, len(vals))
    return header + lengths_bytes + bytes(out)


def decode_u16_huffman(encoded: bytes) -> bytes:
    if len(encoded) < HEADER_BYTES + ALPHABET:
        raise ValueError("encoded input too short")
    magic, version, padding, count = struct.unpack("<4sBB2xQ", encoded[:HEADER_BYTES])
    if magic != b"QHUF" or version != 1:
        raise ValueError("unsupported Huffman container")
    lengths = encoded[HEADER_BYTES:HEADER_BYTES + ALPHABET]
    payload = encoded[HEADER_BYTES + ALPHABET:]
    root: dict = {}
    code = 0
    previous_len = 0
    used = [(sym, length) for sym, length in enumerate(lengths) if length]
    used.sort(key=lambda x: (x[1], x[0]))
    for sym, length in used:
        code <<= length - previous_len
        node = root
        for bit_index in range(length - 1, -1, -1):
            bit = (code >> bit_index) & 1
            node = node.setdefault(bit, {})
        node["sym"] = sym
        code += 1
        previous_len = length
    out = np.empty(count, dtype="<u2")
    node = root
    depth = 0
    out_i = 0
    total_bits = len(payload) * 8 - padding
    bit_pos = 0
    for byte in payload:
        for bit_index in range(7, -1, -1):
            if bit_pos >= total_bits or out_i >= count:
                break
            bit = (byte >> bit_index) & 1
            node = node[bit]
            depth += 1
            bit_pos += 1
            if "sym" in node:
                out[out_i] = node["sym"]
                out_i += 1
                node = root
                depth = 0
        if bit_pos >= total_bits or out_i >= count:
            break
    if out_i != count:
        raise ValueError(f"decoded {out_i} symbols, expected {count}")
    return out.tobytes()


def huffman_u16_measure(data: bytes) -> dict:
    encoded = encode_u16_huffman(data)
    decoded = decode_u16_huffman(encoded)
    payload = len(encoded) - HEADER_BYTES - ALPHABET
    return {
        "codec": "static canonical Huffman over uint16 symbols",
        "input_bytes": len(data),
        "encoded_bytes": len(encoded),
        "payload_bytes": payload,
        "metadata_bytes": HEADER_BYTES + ALPHABET,
        "ratio_including_metadata": len(encoded) / len(data),
        "ratio_payload_only": payload / len(data),
        "exact_roundtrip": decoded == data,
    }
