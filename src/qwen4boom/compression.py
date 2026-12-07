"""Compression and byte-statistics helpers used by Phase 1 experiments."""

from __future__ import annotations

import hashlib
import lzma
import math
import zlib
from collections import Counter
from typing import Any

import numpy as np
import zstandard as zstd


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_entropy_bits_per_byte(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / len(data)
    return float(-np.sum(probs * np.log2(probs)))


def entropy_bytes_lower_bound(data: bytes) -> float:
    return byte_entropy_bits_per_byte(data) * len(data) / 8.0


def u16_entropy_bits_per_value(data: bytes) -> float:
    """Empirical zero-order entropy of little-endian uint16 symbols."""
    if len(data) % 2:
        raise ValueError("u16 entropy requires an even byte length")
    vals = np.frombuffer(data, dtype="<u2")
    if not len(vals):
        return 0.0
    counts = np.bincount(vals, minlength=65536).astype(np.float64)
    probs = counts[counts > 0] / len(vals)
    return float(-np.sum(probs * np.log2(probs)))


def zstd_compress(data: bytes, level: int = 3) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(data)


def zstd_decompress(data: bytes) -> bytes:
    return zstd.ZstdDecompressor().decompress(data)


def zlib_compress(data: bytes, level: int = 6) -> bytes:
    return zlib.compress(data, level)


def lzma_compress(data: bytes) -> bytes:
    return lzma.compress(data, preset=6)


def exact_codec_result(data: bytes, codec: str, encoded: bytes, decoded: bytes) -> dict[str, Any]:
    ok = decoded == data
    return {
        "codec": codec,
        "input_bytes": len(data),
        "encoded_bytes": len(encoded),
        "ratio": len(encoded) / len(data) if data else math.nan,
        "exact_roundtrip": ok,
        "input_sha256": sha256_hex(data),
        "decoded_sha256": sha256_hex(decoded),
    }


def compression_measurements(data: bytes, run_lzma: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "input_bytes": len(data),
        "sha256": sha256_hex(data),
        "byte_entropy_bits_per_byte": byte_entropy_bits_per_byte(data),
        "u16_entropy_bits_per_value": u16_entropy_bits_per_value(data) if len(data) % 2 == 0 else None,
        "u16_zero_order_entropy_ratio_vs_bf16": (u16_entropy_bits_per_value(data) / 16.0) if len(data) % 2 == 0 else None,
        "independent_byte_entropy_lower_bound_bytes": entropy_bytes_lower_bound(data),
    }
    for level in (1, 3, 9, 19):
        encoded = zstd_compress(data, level)
        result[f"zstd{level}"] = exact_codec_result(data, f"zstd{level}", encoded, zstd_decompress(encoded))
    encoded = zlib_compress(data, 6)
    result["zlib6"] = exact_codec_result(data, "zlib6", encoded, zlib.decompress(encoded))
    if run_lzma:
        encoded = lzma_compress(data)
        result["lzma6"] = exact_codec_result(data, "lzma6", encoded, lzma.decompress(encoded))
    return result


def split_even_odd(data: bytes) -> tuple[bytes, bytes]:
    arr = np.frombuffer(data, dtype=np.uint8)
    return arr[0::2].tobytes(), arr[1::2].tobytes()


def bf16_component_stats(data: bytes) -> dict[str, Any]:
    """Measure endian-aware BF16 component entropy and separated codec sizes.

    BF16 bits are sign(1), exponent(8), mantissa(7).  Because safetensors are
    little-endian, bit decomposition is performed after interpreting each pair
    as a uint16 rather than merely treating high/low bytes as semantic fields.
    """
    u16 = np.frombuffer(data, dtype="<u2")
    sign = ((u16 >> 15) & 1).astype(np.uint8)
    exponent = ((u16 >> 7) & 0xFF).astype(np.uint8)
    mantissa = (u16 & 0x7F).astype(np.uint8)
    even, odd = split_even_odd(data)
    out: dict[str, Any] = {
        "sign_bit_entropy_bits": float(binary_entropy(sign.mean())) if len(sign) else 0.0,
        "exponent_entropy_bits_per_value": byte_entropy_bits_per_byte(exponent.tobytes()),
        "mantissa_entropy_bits_per_value": byte_entropy_bits_per_byte(mantissa.tobytes()),
        "even_byte_entropy": byte_entropy_bits_per_byte(even),
        "odd_byte_entropy": byte_entropy_bits_per_byte(odd),
    }
    for label, part in (("even_bytes", even), ("odd_bytes", odd), ("exponent_bytes", exponent.tobytes()), ("mantissa_bytes", mantissa.tobytes())):
        enc = zstd_compress(part, 9)
        out[label] = {
            "input_bytes": len(part),
            "zstd9_bytes": len(enc),
            "zstd9_ratio": len(enc) / len(part) if part else math.nan,
            "entropy_lower_bound_bytes": entropy_bytes_lower_bound(part),
        }
    return out


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1 - p) * math.log2(1 - p))


def xor_delta_encode_u16(data: bytes) -> bytes:
    vals = np.frombuffer(data, dtype="<u2").copy()
    original = vals.copy()
    if len(vals) > 1:
        vals[1:] = original[1:] ^ original[:-1]
    return vals.astype("<u2").tobytes()


def subtract_delta_encode_u16(data: bytes) -> bytes:
    vals = np.frombuffer(data, dtype="<u2").copy()
    original = vals.copy()
    if len(vals) > 1:
        vals[1:] = (original[1:].astype(np.int32) - original[:-1].astype(np.int32)).astype(np.uint16)
    return vals.astype("<u2").tobytes()


def xor_delta_decode_u16(data: bytes) -> bytes:
    vals = np.frombuffer(data, dtype="<u2").copy()
    vals = np.bitwise_xor.accumulate(vals, dtype=np.uint16)
    return vals.astype("<u2").tobytes()


def subtract_delta_decode_u16(data: bytes) -> bytes:
    vals = np.frombuffer(data, dtype="<u2").copy()
    vals = (np.cumsum(vals, dtype=np.uint64) & 0xFFFF).astype(np.uint16)
    return vals.astype("<u2").tobytes()


def delta_codec_stats(data: bytes) -> dict[str, Any]:
    out = {}
    transforms = (
        ("xor_delta_u16", xor_delta_encode_u16(data), xor_delta_decode_u16),
        ("sub_delta_u16", subtract_delta_encode_u16(data), subtract_delta_decode_u16),
    )
    for name, encoded_payload, decoder in transforms:
        comp = zstd_compress(encoded_payload, 9)
        decompressed = zstd_decompress(comp)
        reconstructed = decoder(decompressed)
        out[name] = {
            "transformed_entropy_bits_per_byte": byte_entropy_bits_per_byte(encoded_payload),
            "zstd9_bytes": len(comp),
            "zstd9_ratio_vs_original": len(comp) / len(data) if data else math.nan,
            "exact_transform": True,
            "exact_roundtrip": reconstructed == data,
            "reconstructed_sha256": sha256_hex(reconstructed),
        }
    return out


def bitplane_stats(data: bytes) -> dict[str, Any]:
    """Pack each BF16 bit position separately and measure zstd size.

    This is an exact reversible transformation followed by zstd; metadata for
    row/tensor shape is not included here and is reported as overhead caveat.
    """
    vals = np.frombuffer(data, dtype="<u2")
    planes = []
    total = 0
    compressed_planes: list[bytes] = []
    for bit in range(16):
        bits = ((vals >> bit) & 1).astype(np.uint8)
        packed = np.packbits(bits).tobytes()
        comp = zstd_compress(packed, 9)
        compressed_planes.append(comp)
        planes.append({
            "bit": bit,
            "packed_bytes": len(packed),
            "zstd9_bytes": len(comp),
            "entropy_bits": binary_entropy(float(bits.mean())) if len(bits) else 0.0,
        })
        total += len(comp)
    reconstructed_vals = np.zeros_like(vals)
    for bit, comp in enumerate(compressed_planes):
        packed = zstd_decompress(comp)
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=len(vals)).astype(np.uint16)
        reconstructed_vals |= bits << bit
    reconstructed = reconstructed_vals.astype("<u2").tobytes()
    return {
        "planes": planes,
        "sum_plane_zstd9_bytes": total,
        "ratio_vs_original": total / len(data) if data else math.nan,
        "exact_roundtrip": reconstructed == data,
        "reconstructed_sha256": sha256_hex(reconstructed),
        "metadata_caveat": "per-plane compressed sizes exclude container, lengths, shape and indexing metadata",
    }


def block_dedup_stats(data: bytes, block_size: int = 4096) -> dict[str, Any]:
    blocks = [data[i:i + block_size] for i in range(0, len(data), block_size)]
    hashes = [hashlib.sha256(block).digest() for block in blocks]
    unique = len(set(hashes))
    duplicate_count = len(blocks) - unique
    counter = Counter(hashes)
    indices = []
    reverse: dict[bytes, int] = {}
    for h in hashes:
        if h not in reverse:
            reverse[h] = len(reverse)
        indices.append(reverse[h])
    max_index_bytes = math.ceil(math.log2(max(unique, 1)) / 8)
    estimated_index_bytes = len(indices) * max_index_bytes
    first_occurrences = []
    seen = set()
    for i, h in enumerate(hashes):
        if h not in seen:
            seen.add(h)
            first_occurrences.append(i)
    unique_payload_bytes = sum(len(blocks[i]) for i in first_occurrences)
    return {
        "block_size": block_size,
        "blocks": len(blocks),
        "unique_blocks": unique,
        "duplicate_blocks": duplicate_count,
        "duplicate_fraction": duplicate_count / len(blocks) if blocks else 0.0,
        "estimated_unique_payload_plus_index_bytes": unique_payload_bytes + estimated_index_bytes,
        "estimated_ratio_excluding_container_metadata": (unique_payload_bytes + estimated_index_bytes) / len(data) if data else math.nan,
    }


def compression_ratio(original_bytes: int, encoded_bytes: int) -> float:
    return original_bytes / encoded_bytes if encoded_bytes else math.inf
