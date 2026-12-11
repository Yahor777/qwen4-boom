#!/usr/bin/env python3
"""Deterministic sparse exact-BF16 exception memory format for canonical PLE row ids."""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import WIDTH, bf16_bits, bf16_from_bits

EXC_MAGIC = b"PLEEXC13"
EXC_VERSION = 1
EXC_HEADER_BYTES = 4096
EXC_HEADER_STRUCT = struct.Struct("<8sIIQQ")
EXC_ROW_BYTES = 2 * WIDTH
EXC_ID_BYTES = 4


def exc_layout(row_count: int) -> dict:
    payload_offset = EXC_HEADER_BYTES
    payload_len = int(row_count) * EXC_ROW_BYTES
    ids_offset = payload_offset + payload_len
    ids_len = int(row_count) * EXC_ID_BYTES
    return {
        "payload_offset": payload_offset,
        "payload_len": payload_len,
        "ids_offset": ids_offset,
        "ids_len": ids_len,
        "total_bytes": ids_offset + ids_len,
    }


def manifest_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def write_exception_container(path: Path, row_ids: np.ndarray, rows: np.ndarray, manifest: dict) -> dict:
    row_ids = np.asarray(row_ids, dtype=np.uint32).reshape(-1)
    rows = np.asarray(rows, dtype=np.float32)
    if rows.shape != (len(row_ids), WIDTH):
        raise ValueError("rows shape must be [len(row_ids),128]")
    if len(row_ids) and (np.any(row_ids[:-1] >= row_ids[1:])):
        raise ValueError("row_ids must be strictly increasing for binary-search lookup")
    bits = bf16_bits(rows)
    if not np.array_equal(bf16_from_bits(bits).view(np.uint32), rows.view(np.uint32)):
        raise ValueError("exception rows are not exact BF16 values")
    layout = exc_layout(len(row_ids))
    manifest = dict(manifest)
    manifest.update({
        "format": "PLEEXC13",
        "version": EXC_VERSION,
        "row_count": int(len(row_ids)),
        "row_width": WIDTH,
        "payload": "exact BF16 rows, 256 bytes each, in sorted canonical row-id order",
        "index": "uint32 sorted canonical row ids after payload; binary search membership",
        "layout": layout,
        "collision_handling": "canonical row_id keys; original n-gram hash collisions share the same row vector exactly",
    })
    mb = manifest_bytes(manifest)
    if len(mb) > EXC_HEADER_BYTES - 128:
        raise ValueError("exception manifest too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        header = bytearray(EXC_HEADER_BYTES)
        EXC_HEADER_STRUCT.pack_into(header, 0, EXC_MAGIC, EXC_VERSION, len(row_ids), layout["total_bytes"], len(mb))
        header[128:128 + len(mb)] = mb
        with tmp.open("w+b") as f:
            f.write(header)
            f.write(bits.astype("<u2").tobytes())
            f.write(row_ids.astype("<u4").tobytes())
            if f.tell() != layout["total_bytes"]:
                raise AssertionError("exception layout size mismatch")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"path": str(path), "size_bytes": layout["total_bytes"], "row_count": int(len(row_ids)), "layout": layout}


def read_exception_container(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < EXC_HEADER_BYTES:
        raise ValueError("truncated exception container")
    magic, version, count, total_bytes, manifest_len = EXC_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != EXC_MAGIC or version != EXC_VERSION:
        raise ValueError("invalid exception container header")
    if total_bytes != len(raw):
        raise ValueError("exception container size mismatch")
    layout = exc_layout(count)
    if layout["total_bytes"] != total_bytes:
        raise ValueError("exception container layout mismatch")
    manifest = json.loads(bytes(raw[128:128 + manifest_len]).decode("ascii"))
    payload = np.frombuffer(raw, dtype="<u2", count=count * WIDTH, offset=layout["payload_offset"]).reshape(count, WIDTH)
    ids = np.frombuffer(raw, dtype="<u4", count=count, offset=layout["ids_offset"])
    return {"raw": raw, "manifest": manifest, "row_ids": ids, "payload_bits": payload, "layout": layout}


def exception_positions(ids: np.ndarray, query_row_ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.uint32)
    query = np.asarray(query_row_ids, dtype=np.uint32)
    pos = np.searchsorted(ids, query)
    valid = (pos < len(ids)) & (pos >= 0)
    out = np.full(len(query), -1, dtype=np.int64)
    if len(ids):
        hit = valid & (ids[np.clip(pos, 0, len(ids) - 1)] == query)
        out[hit] = pos[hit]
    return out


def decode_exception_rows(container: dict, query_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = exception_positions(container["row_ids"], query_row_ids)
    hit = pos >= 0
    out = np.zeros((len(pos), WIDTH), dtype=np.float32)
    if np.any(hit):
        bits = container["payload_bits"][pos[hit]]
        out[hit] = bf16_from_bits(bits)
    return out, hit
