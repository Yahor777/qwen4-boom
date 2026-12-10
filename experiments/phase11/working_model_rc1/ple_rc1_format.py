"""Deterministic PLE-RC1 sparse bounded container and decoder reference.

The full production layout is head-segmented direct-row payload.  The bounded artifact uses
the same row payload/decode semantics inside a sparse directory so it can be committed without
materializing the 160M-row table.
"""
from __future__ import annotations

import json
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES, ple_rows_for_tokens  # noqa: E402
from phase5_common import bf16_round_np  # noqa: E402

MAGIC = b"PLERC1\0\0"
VERSION = 1
HEADER_BYTES = 4096
WIDTH = 128
HEADS = 16
CONFIGS = {
    1: {"name": "pvq_b8_k256_exact_fullgram", "short": "M17", "block": 8, "k": 256, "index_bits": 8, "payload": 17},
    2: {"name": "pvq_b4_k256_exact_fullgram", "short": "H33", "block": 4, "k": 256, "index_bits": 8, "payload": 33},
    3: {"name": "pvq_b8_k64_exact_fullgram", "short": "L13", "block": 8, "k": 64, "index_bits": 6, "payload": 13},
    4: {"name": "pvq_b8_k16_exact_fullgram", "short": "X9", "block": 8, "k": 16, "index_bits": 4, "payload": 9},
    5: {"name": "pvq_b4_k16_exact_fullgram", "short": "C17", "block": 4, "k": 16, "index_bits": 4, "payload": 17},
}
CONFIG_BY_NAME = {v["name"]: (k, v) for k, v in CONFIGS.items()}


SECTION_ALIGNMENT_BYTES = 4096


def align_section(x: int) -> int:
    return (x + SECTION_ALIGNMENT_BYTES - 1) & ~(SECTION_ALIGNMENT_BYTES - 1)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    y = bf16_round_np(np.asarray(x, dtype=np.float32)).astype(np.float32)
    return (y.view(np.uint32) >> 16).astype(np.uint16)


def bf16_from_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    idx = np.asarray(indices, dtype=np.uint8).reshape(-1)
    if bits == 8:
        return idx.tobytes()
    out = np.zeros((len(idx) * bits + 7) // 8, dtype=np.uint8)
    for pos, val in enumerate(idx):
        bitpos = pos * bits
        for bit in range(bits):
            if int(val) & (1 << bit):
                out[(bitpos + bit) // 8] |= np.uint8(1 << ((bitpos + bit) % 8))
    return out.tobytes()


def unpack_indices(data: bytes | np.ndarray, count: int, bits: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray)) else np.asarray(data, dtype=np.uint8)
    if bits == 8:
        return raw[:count].copy()
    out = np.zeros(count, dtype=np.uint8)
    for pos in range(count):
        val = 0
        bitpos = pos * bits
        for bit in range(bits):
            val |= ((int(raw[(bitpos + bit) // 8]) >> ((bitpos + bit) % 8)) & 1) << bit
        out[pos] = val
    return out


def pack_row_payload(assignment: np.ndarray, scale_index: int, config_id: int) -> bytes:
    cfg = CONFIGS[config_id]
    nb = WIDTH // cfg["block"]
    a = np.asarray(assignment, dtype=np.uint8).reshape(-1)
    if len(a) != nb:
        raise ValueError("assignment width mismatch")
    body = pack_indices(a, cfg["index_bits"])
    payload = body + bytes([int(scale_index) & 0xFF])
    if len(payload) != cfg["payload"]:
        raise AssertionError("payload size mismatch")
    return payload


def unpack_row_payload(payload: bytes | np.ndarray, config_id: int) -> tuple[np.ndarray, int]:
    cfg = CONFIGS[config_id]
    raw = np.frombuffer(payload, dtype=np.uint8) if isinstance(payload, (bytes, bytearray)) else np.asarray(payload, dtype=np.uint8)
    if len(raw) != cfg["payload"]:
        raise ValueError("payload size mismatch")
    nb = WIDTH // cfg["block"]
    return unpack_indices(raw[:-1], nb, cfg["index_bits"]), int(raw[-1])


def head_for_row(row_id: int) -> tuple[int, int]:
    offsets = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    h = int(np.searchsorted(offsets, int(row_id), side="right") - 1)
    if h < 0 or h >= HEADS:
        raise ValueError("row id outside PLE range")
    local = int(row_id) - int(offsets[h])
    if local < 0 or local >= int(PLE_HEAD_VOCAB_SIZES[h]):
        raise ValueError("row id outside head range")
    return h, local


def decode_payload(payload: bytes | np.ndarray, config_id: int, shape_codebook_bits: np.ndarray, scale_codebook_bits: np.ndarray) -> np.ndarray:
    cfg = CONFIGS[config_id]
    assignment, scale_idx = unpack_row_payload(payload, config_id)
    nb = WIDTH // cfg["block"]
    shape = np.zeros(WIDTH, dtype=np.float32)
    for b in range(nb):
        sl = slice(b * cfg["block"], (b + 1) * cfg["block"])
        shape[sl] = bf16_from_bits(shape_codebook_bits[b, assignment[b]])
    scale = float(bf16_from_bits(np.array([scale_codebook_bits[scale_idx]], dtype=np.uint16))[0])
    return bf16_round_np(np.float32(scale) * shape.astype(np.float32))


def manifest_json(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def write_sparse_container(
    path: Path,
    row_ids: np.ndarray,
    payloads: list[bytes],
    head_config_ids: list[int],
    shape_codebooks_bits: np.ndarray,
    scale_codebooks_bits: np.ndarray,
    source_hashes: dict,
) -> dict:
    row_ids = np.asarray(row_ids, dtype=np.uint32)
    if len(row_ids) != len(payloads):
        raise ValueError("row/payload count mismatch")
    order = np.argsort(row_ids, kind="stable")
    if len(row_ids) and np.any(row_ids[order][1:] == row_ids[order][:-1]):
        raise ValueError("duplicate row id in sparse container; collisions must be resolved before packing")
    row_ids = row_ids[order]
    payloads = [payloads[int(i)] for i in order]
    for rid, payload in zip(row_ids, payloads):
        h, _local = head_for_row(int(rid))
        if len(payload) != CONFIGS[head_config_ids[h]]["payload"]:
            raise ValueError("payload/config mismatch")

    metadata_parts = []
    metadata_offsets = []
    off = 0
    for h in range(HEADS):
        off = align_section(off)
        metadata_offsets.append(off)
        cfg = CONFIGS[head_config_ids[h]]
        nb = WIDTH // cfg["block"]
        sb = np.asarray(shape_codebooks_bits[h], dtype=np.uint16)
        cb = np.asarray(scale_codebooks_bits[h], dtype=np.uint16)
        if cb.size != 256:
            raise ValueError(f"head{h} scale codebook entries {cb.size} != 256")
        if sb.size != nb * cfg["k"] * cfg["block"]:
            raise ValueError(f"head{h} shape codebook size mismatch")
        blob = cb.astype("<u2").tobytes() + sb.astype("<u2").tobytes()
        metadata_parts.append((off, blob))
        off += len(blob)
    metadata_len = align_section(off)

    entry_count = len(row_ids)
    directory_len = align_section(entry_count * 16)
    payload_offsets = np.zeros(entry_count, dtype=np.uint64)
    payload_blob_parts = []
    poff = 0
    for i, payload in enumerate(payloads):
        payload_offsets[i] = poff
        payload_blob_parts.append(payload)
        poff += len(payload)
    payload_blob = b"".join(payload_blob_parts)
    payload_len = align_section(len(payload_blob))

    header_len = HEADER_BYTES
    metadata_offset = header_len
    directory_offset = metadata_offset + metadata_len
    payload_offset = directory_offset + directory_len
    file_size = payload_offset + payload_len
    manifest = {
        "format": "PLE_RC1_SPARSE_BOUNDED",
        "version": VERSION,
        "row_width": WIDTH,
        "heads": HEADS,
        "coverage": "sparse_bounded_rows_only",
        "row_count": entry_count,
        "valid_row_end": int(PLE_HEAD_OFFSETS[-1] + PLE_HEAD_VOCAB_SIZES[-1]),
        "trailing_unaddressed_rows": 498,
        "head_offsets": [int(x) for x in PLE_HEAD_OFFSETS],
        "head_vocab_sizes": [int(x) for x in PLE_HEAD_VOCAB_SIZES],
        "head_config_ids": [int(x) for x in head_config_ids],
        "configs": {str(k): v for k, v in CONFIGS.items()},
        "metadata_offsets": metadata_offsets,
        "directory_offset": directory_offset,
        "payload_offset": payload_offset,
        "collision_handling": "row_id is canonical direct PLE row identity; duplicate sparse row_ids are rejected, n-gram hash collisions inherit original PLE semantics",
        "token_hashing": "exact Phase8 ple_rows_for_tokens; uint64 wrap multipliers, EOS cut rule, token-major heads 0..15",
        "source_hashes": source_hashes,
    }
    mb = manifest_json(manifest)
    if len(mb) > HEADER_BYTES - 128:
        raise ValueError("manifest does not fit fixed header")

    directory = bytearray(directory_len)
    for i, rid in enumerate(row_ids):
        struct.pack_into("<IQBxxx", directory, i * 16, int(rid), int(payload_offsets[i]), len(payloads[i]))

    header = bytearray(HEADER_BYTES)
    struct.pack_into(
        "<8sIIQQQQQQ",
        header,
        0,
        MAGIC,
        VERSION,
        HEADER_BYTES,
        int(PLE_HEAD_OFFSETS[-1] + PLE_HEAD_VOCAB_SIZES[-1]),
        metadata_offset,
        directory_offset,
        payload_offset,
        file_size,
        len(mb),
    )
    header[128:128 + len(mb)] = mb

    buf = bytearray(file_size)
    buf[:HEADER_BYTES] = header
    for rel, blob in metadata_parts:
        start = metadata_offset + rel
        buf[start:start + len(blob)] = blob
    buf[directory_offset:directory_offset + directory_len] = directory
    buf[payload_offset:payload_offset + len(payload_blob)] = payload_blob
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    manifest.update({"file_size": file_size, "metadata_len": metadata_len, "directory_len": directory_len, "payload_len": payload_len})
    return manifest


def read_sparse_container(path: Path) -> dict:
    raw = path.read_bytes()
    magic, version, header_bytes, valid_end, metadata_offset, directory_offset, payload_offset, file_size, manifest_len = struct.unpack_from("<8sIIQQQQQQ", raw, 0)
    if magic != MAGIC or version != VERSION or header_bytes != HEADER_BYTES or file_size != len(raw):
        raise ValueError("invalid PLE_RC1 container header")
    manifest = json.loads(raw[128:128 + manifest_len].decode("ascii"))
    count = int(manifest["row_count"])
    ids = np.zeros(count, dtype=np.uint32)
    offsets = np.zeros(count, dtype=np.uint64)
    lens = np.zeros(count, dtype=np.uint8)
    for i in range(count):
        ids[i], offsets[i], lens[i] = struct.unpack_from("<IQBxxx", raw, directory_offset + i * 16)
    return {"raw": raw, "manifest": manifest, "row_ids": ids, "payload_offsets": offsets, "payload_lens": lens, "metadata_offset": metadata_offset, "payload_offset": payload_offset}


def read_direct_container(path: Path) -> dict:
    """Memory-map a direct production container without materializing its payload in RAM."""
    f = path.open("rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version, header_bytes, valid_end, metadata_offset, _zero, payload_offset, file_size, manifest_len = struct.unpack_from("<8sIIQQQQQQ", mm, 0)
    if magic != MAGIC or version != VERSION or header_bytes != HEADER_BYTES or file_size != len(mm):
        mm.close(); f.close()
        raise ValueError("invalid direct PLE_RC1 container header")
    manifest = json.loads(bytes(mm[128:128 + manifest_len]).decode("ascii"))
    if manifest.get("format") != "PLE_RC1_DIRECT":
        mm.close(); f.close()
        raise ValueError("not a direct PLE_RC1 container")
    return {"file": f, "raw": mm, "manifest": manifest, "metadata_offset": metadata_offset, "payload_offset": payload_offset}


def load_direct_head_codebooks(container: dict, head: int) -> tuple[np.ndarray, np.ndarray]:
    cache = container.setdefault("_codebook_cache", {})
    if head in cache:
        return cache[head]
    cfg = CONFIGS[int(container["manifest"]["head_config_ids"][head])]
    rel = int(container["manifest"]["metadata_offsets"][head])
    start = int(container["metadata_offset"]) + rel
    raw = container["raw"]
    scale = np.frombuffer(raw[start:start + 512], dtype="<u2").copy()
    nb = WIDTH // cfg["block"]
    shape_count = nb * cfg["k"] * cfg["block"]
    shape = np.frombuffer(raw[start + 512:start + 512 + shape_count * 2], dtype="<u2").copy().reshape(nb, cfg["k"], cfg["block"])
    cache[head] = (shape, scale)
    return shape, scale


def lookup_direct_payload(container: dict, row_id: int) -> bytes:
    h, local = head_for_row(row_id)
    cfg = CONFIGS[int(container["manifest"]["head_config_ids"][h])]
    start = int(container["payload_offset"]) + int(container["manifest"]["payload_offsets"][h]) + local * cfg["payload"]
    return bytes(container["raw"][start:start + cfg["payload"]])


def decode_row_direct(container: dict, row_id: int) -> np.ndarray:
    h, _local = head_for_row(row_id)
    cfg_id = int(container["manifest"]["head_config_ids"][h])
    shape, scale = load_direct_head_codebooks(container, h)
    return decode_payload(lookup_direct_payload(container, row_id), cfg_id, shape, scale)


def decode_rows_direct(container: dict, row_indices: np.ndarray | list[int]) -> np.ndarray:
    return np.stack([decode_row_direct(container, int(r)) for r in np.asarray(row_indices).reshape(-1)])


def load_head_codebooks(container: dict, head: int) -> tuple[np.ndarray, np.ndarray]:
    cache = container.setdefault("_codebook_cache", {})
    if head in cache:
        return cache[head]
    cfg = CONFIGS[int(container["manifest"]["head_config_ids"][head])]
    rel = int(container["manifest"]["metadata_offsets"][head])
    start = int(container["metadata_offset"]) + rel
    scale = np.frombuffer(container["raw"][start:start + 512], dtype="<u2").copy()
    nb = WIDTH // cfg["block"]
    shape_count = nb * cfg["k"] * cfg["block"]
    shape = np.frombuffer(container["raw"][start + 512:start + 512 + shape_count * 2], dtype="<u2").copy().reshape(nb, cfg["k"], cfg["block"])
    cache[head] = (shape, scale)
    return shape, scale


def lookup_payload(container: dict, row_id: int) -> bytes:
    ids = container["row_ids"]
    pos = int(np.searchsorted(ids, np.uint32(row_id)))
    if pos >= len(ids) or int(ids[pos]) != int(row_id):
        raise KeyError(f"row_id {row_id} not present in sparse bounded artifact")
    off = int(container["payload_offsets"][pos])
    ln = int(container["payload_lens"][pos])
    start = int(container["payload_offset"]) + off
    return container["raw"][start:start + ln]


def decode_row(container: dict, row_id: int) -> np.ndarray:
    h, _local = head_for_row(row_id)
    cfg_id = int(container["manifest"]["head_config_ids"][h])
    shape, scale = load_head_codebooks(container, h)
    return decode_payload(lookup_payload(container, row_id), cfg_id, shape, scale)


def decode_rows_sparse(container: dict, row_indices: np.ndarray | list[int]) -> np.ndarray:
    return np.stack([decode_row(container, int(r)) for r in np.asarray(row_indices).reshape(-1)])


def decode_ple_rows(container: dict, row_indices: np.ndarray | list[int]) -> np.ndarray:
    """Batch row lookup API matching the RC1 contract's decode_ple_rows semantics."""
    fmt = container.get("manifest", {}).get("format")
    if fmt == "PLE_RC1_DIRECT":
        return decode_rows_direct(container, row_indices)
    if fmt == "PLE_RC1_SPARSE_BOUNDED":
        return decode_rows_sparse(container, row_indices)
    raise ValueError(f"unsupported PLE_RC1 container format {fmt!r}")


__all__ = [
    "CONFIGS", "CONFIG_BY_NAME", "decode_row", "decode_rows_direct", "decode_rows_sparse", "decode_ple_rows", "decode_payload", "head_for_row", "load_head_codebooks",
    "lookup_payload", "read_direct_container", "lookup_direct_payload", "decode_row_direct", "pack_indices", "pack_row_payload", "ple_rows_for_tokens", "read_sparse_container",
    "unpack_indices", "unpack_row_payload", "write_sparse_container", "bf16_bits", "bf16_from_bits",
]
