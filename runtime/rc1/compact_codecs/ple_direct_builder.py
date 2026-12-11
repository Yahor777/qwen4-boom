#!/usr/bin/env python3
"""Streaming builder for the full direct-row PLE-RC1 production layout.

The builder consumes a compact binary stream of already encoded rows.  It does not need or use
teacher activations or the original uncompressed PLE after encoding.  This VM does not contain the
full original PLE table, so the committed artifact is a bounded sparse slice; this builder is the
reproducible production writer for agents/machines that have encoded full-row shards.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
try:
    from .ple_constants import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES
    from .ple_rc1_format import CONFIGS, HEADER_BYTES, MAGIC, VERSION, WIDTH, align_section, head_for_row, manifest_json
except ImportError:  # direct script execution
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ple_constants import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES
    from ple_rc1_format import CONFIGS, HEADER_BYTES, MAGIC, VERSION, WIDTH, align_section, head_for_row, manifest_json

INPUT_MAGIC = b"PLENC1\0\0"
INPUT_VERSION = 1
INPUT_HEADER = struct.Struct("<8sIIII")
INPUT_RECORD_FIXED = struct.Struct("<I")
DIRECT_FORMAT = "PLE_RC1_DIRECT"


def write_encoded_stream(path: Path, rows: np.ndarray, payloads: list[bytes]) -> None:
    """Write a deterministic encoded-row shard used as streaming builder input."""
    rows = np.asarray(rows, dtype=np.uint32)
    if len(rows) != len(payloads):
        raise ValueError("row/payload count mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(INPUT_HEADER.pack(INPUT_MAGIC, INPUT_VERSION, 0, len(rows), 0))
        for rid, payload in zip(rows, payloads):
            f.write(INPUT_RECORD_FIXED.pack(int(rid)))
            f.write(payload)


def direct_layout(head_config_ids: list[int]) -> dict:
    metadata_offsets = []
    off = 0
    for h, cfg_id in enumerate(head_config_ids):
        cfg = CONFIGS[cfg_id]
        off = align_section(off)
        metadata_offsets.append(off)
        off += 512 + (WIDTH // cfg["block"]) * cfg["k"] * cfg["block"] * 2
    metadata_len = align_section(off)
    payload_offsets = []
    poff = 0
    for h, cfg_id in enumerate(head_config_ids):
        poff = align_section(poff)
        payload_offsets.append(poff)
        poff += int(PLE_HEAD_VOCAB_SIZES[h]) * CONFIGS[cfg_id]["payload"]
    payload_len = align_section(poff)
    return {"metadata_offsets": metadata_offsets, "metadata_len": metadata_len, "payload_offsets": payload_offsets, "payload_len": payload_len}


def build_direct_container(
    input_path: Path,
    output_path: Path,
    head_config_ids: list[int],
    shape_codebooks_bits: list[np.ndarray],
    scale_codebooks_bits: list[np.ndarray],
    source_hashes: dict,
    require_complete: bool = True,
) -> dict:
    """Stream encoded rows into the direct-row production file without materializing it in RAM."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must differ")
    layout = direct_layout(head_config_ids)
    metadata_offset = HEADER_BYTES
    payload_offset = metadata_offset + layout["metadata_len"]
    file_size = payload_offset + layout["payload_len"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("rb") as inp:
        hdr = inp.read(INPUT_HEADER.size)
        if len(hdr) != INPUT_HEADER.size:
            raise ValueError("truncated encoded stream header")
        magic, version, flags, count, reserved = INPUT_HEADER.unpack(hdr)
        if magic != INPUT_MAGIC or version != INPUT_VERSION:
            raise ValueError("invalid encoded stream header")
        valid_end = int(PLE_HEAD_OFFSETS[-1] + PLE_HEAD_VOCAB_SIZES[-1])
        seen = bytearray((valid_end + 7) // 8)
        written = 0
        with output_path.open("wb") as out:
            # Create the logical production-sized file.  Missing rows are zero only for incomplete
            # diagnostics; require_complete=True rejects such output as production evidence.
            out.truncate(file_size)
            for _ in range(count):
                raw = inp.read(4)
                if len(raw) != 4:
                    raise ValueError("truncated encoded row record")
                rid = INPUT_RECORD_FIXED.unpack(raw)[0]
                h, local = head_for_row(int(rid))
                cfg = CONFIGS[int(head_config_ids[h])]
                payload = inp.read(cfg["payload"])
                if len(payload) != cfg["payload"]:
                    raise ValueError("truncated row payload")
                bit = int(rid) // 8
                mask = 1 << (int(rid) % 8)
                if seen[bit] & mask:
                    raise ValueError(f"duplicate row_id {rid}; resolve collisions before packing")
                seen[bit] |= mask
                pos = payload_offset + layout["payload_offsets"][h] + local * cfg["payload"]
                out.seek(pos)
                out.write(payload)
                written += 1
            if inp.read(1):
                raise ValueError("trailing bytes in encoded stream")
        if require_complete and written != valid_end:
            raise ValueError(f"incomplete direct production input: {written}/{valid_end} rows")

    manifest = {
        "format": DIRECT_FORMAT,
        "version": VERSION,
        "row_width": WIDTH,
        "heads": 16,
        "coverage": "complete_direct_rows" if require_complete else "partial_direct_rows_diagnostic",
        "rows_written": written,
        "valid_row_end": valid_end,
        "trailing_unaddressed_rows": 498,
        "head_offsets": [int(x) for x in PLE_HEAD_OFFSETS],
        "head_vocab_sizes": [int(x) for x in PLE_HEAD_VOCAB_SIZES],
        "head_config_ids": [int(x) for x in head_config_ids],
        "configs": {str(k): v for k, v in CONFIGS.items()},
        "metadata_offsets": layout["metadata_offsets"],
        "payload_offsets": layout["payload_offsets"],
        "collision_handling": "duplicate input row_ids are rejected; canonical row_id direct indexing has no additional hash collision beyond original PLE semantics",
        "source_hashes": source_hashes,
    }
    mb = manifest_json(manifest)
    if len(mb) > HEADER_BYTES - 128:
        raise ValueError("direct manifest too large")

    # Write metadata/header after streaming payload records.  No row data are held in memory.
    with output_path.open("r+b") as out:
        for h in range(16):
            cfg = CONFIGS[int(head_config_ids[h])]
            nb = WIDTH // cfg["block"]
            scale_arr = np.asarray(scale_codebooks_bits[h], dtype=np.uint16)
            shape_arr = np.asarray(shape_codebooks_bits[h], dtype=np.uint16)
            if scale_arr.size != 256:
                raise ValueError(f"head{h} scale codebook entries {scale_arr.size} != 256")
            if shape_arr.size != nb * cfg["k"] * cfg["block"]:
                raise ValueError(f"head{h} shape codebook size mismatch")
            rel = layout["metadata_offsets"][h]
            start = metadata_offset + rel
            out.seek(start)
            out.write(scale_arr.astype("<u2").tobytes())
            out.write(shape_arr.astype("<u2").tobytes())
        header = bytearray(HEADER_BYTES)
        struct.pack_into(
            "<8sIIQQQQQQ",
            header,
            0,
            MAGIC,
            VERSION,
            HEADER_BYTES,
            valid_end,
            metadata_offset,
            0,
            payload_offset,
            file_size,
            len(mb),
        )
        header[128:128 + len(mb)] = mb
        out.seek(0)
        out.write(header)
    manifest.update({"file_size": file_size, "input_rows": int(count), "input_path": str(input_path), "output_path": str(output_path)})
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--config", type=Path, required=True, help="PLE_CANDIDATE.json with config ids and BF16 codebook artifact")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    cb = np.load(ROOT / cfg["codebook_artifact"])
    manifest = build_direct_container(
        args.input,
        args.output,
        [int(x) for x in cfg["head_config_ids"]],
        [cb[f"head{h}_shape_bf16_bits"] for h in range(16)],
        [cb[f"head{h}_scale_bf16_bits"] for h in range(16)],
        cfg.get("source_hashes", {}),
        require_complete=not args.allow_incomplete,
    )
    print(json.dumps({"event": "phase11_direct_streaming_builder", "rows_written": manifest["rows_written"], "file_size": manifest["file_size"]}))


if __name__ == "__main__":
    main()
