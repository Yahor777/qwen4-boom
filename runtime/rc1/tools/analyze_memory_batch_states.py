#!/usr/bin/env python3
"""Analyze serialized serial-vs-batch sequence states emitted by memory_batch_probe.

The parser is specific to the qwen4exp diagnostic state layout measured in Phase13:
10 attention/indexer layers, 17 positions, 30 recurrent layers. It is an evidence
analysis tool, not a stable GGUF/llama.cpp format API.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def u32(buf, off):
    return struct.unpack_from("<I", buf, off)[0]


def i32(buf, off):
    return struct.unpack_from("<i", buf, off)[0]


def u64(buf, off):
    return struct.unpack_from("<Q", buf, off)[0]


def tensor_array(buf, off, nbytes, typ):
    raw = buf[off:off + nbytes]
    if typ == 0:
        return np.frombuffer(raw, dtype=np.float32)
    if typ == 1:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    raise ValueError(f"unsupported ggml type {typ}")


def compare_region(a_buf, b_buf, off, nbytes, typ):
    a = tensor_array(a_buf, off, nbytes, typ)
    b = tensor_array(b_buf, off, nbytes, typ)
    d = np.abs(a - b)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-30)
    byte_a = np.frombuffer(a_buf[off:off + nbytes], dtype=np.uint8)
    byte_b = np.frombuffer(b_buf[off:off + nbytes], dtype=np.uint8)
    return {
        "bytes": int(nbytes),
        "byte_mismatches": int(np.count_nonzero(byte_a != byte_b)),
        "elements": int(a.size),
        "unequal_elements": int(np.count_nonzero(a != b)),
        "unequal_fraction": float(np.count_nonzero(a != b) / a.size),
        "max_abs": float(np.max(d)),
        "mean_abs": float(np.mean(d)),
        "rms_diff": float(np.sqrt(np.mean(d * d))),
        "max_rel": float(np.max(d / denom)),
    }


def summarize(rows):
    return {
        "max_abs": max(x["max_abs"] for x in rows),
        "max_rel": max(x["max_rel"] for x in rows),
        "mean_rms_diff": float(np.mean([x["rms_diff"] for x in rows])),
        "unequal_fraction_mean": float(np.mean([x["unequal_fraction"] for x in rows])),
    }


def parse_kv_section(a_buf, b_buf, pos, cells, layer_count, row_bytes):
    result = {}
    for kind in ("K", "V"):
        rows = []
        for il in range(layer_count):
            typ = i32(a_buf, pos)
            row = u64(a_buf, pos + 4)
            pos += 12
            if row != row_bytes:
                raise ValueError(f"unexpected {kind}{il} row size {row}, expected {row_bytes}")
            stat = compare_region(a_buf, b_buf, pos, cells * row, typ)
            stat["layer_index"] = il
            rows.append(stat)
            pos += cells * row
        result[kind] = {"layers": rows, "summary": summarize(rows)}
    return result, pos


def positionwise_rows(a_buf, b_buf, off, cells, row_bytes, typ):
    rows = []
    for pos in range(cells):
        stat = compare_region(a_buf, b_buf, off + pos * row_bytes, row_bytes, typ)
        stat["position"] = pos
        rows.append(stat)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial_state")
    ap.add_argument("batch_state")
    ap.add_argument("output_json")
    args = ap.parse_args()
    a_buf = Path(args.serial_state).read_bytes()
    b_buf = Path(args.batch_state).read_bytes()
    if len(a_buf) != len(b_buf):
        raise ValueError("state sizes differ")

    cells = i32(a_buf, 12)
    if cells <= 0 or cells > 1024:
        raise ValueError(f"unexpected attention cell count {cells}")
    attn_layer_count = 10
    attn_row_bytes = 1024
    idx_row_bytes = 512
    out = {
        "schema": "qwen4boom.phase13.memory_batch_region_analysis.v1",
        "evidence_boundary": "layout-specific diagnostic analysis; bitwise differences are decoded as F16/F32 tensors where the measured qwen4exp state layout says so, but this does not prove root cause",
        "state_bytes": len(a_buf),
    }

    pos = 16 + cells * 24 + 16
    attention_data_pos = pos
    attention, pos = parse_kv_section(a_buf, b_buf, pos, cells, attn_layer_count, attn_row_bytes)
    out["attention"] = attention
    k0_off = attention_data_pos + 12
    v0_off = attention_data_pos + attn_layer_count * (12 + cells * attn_row_bytes) + 12
    out["attention"]["positionwise_layer0"] = {
        "K": positionwise_rows(a_buf, b_buf, k0_off, cells, attn_row_bytes, 1),
        "V": positionwise_rows(a_buf, b_buf, v0_off, cells, attn_row_bytes, 1),
    }

    recurrent_base = pos
    if i32(a_buf, recurrent_base + 16) == 40:
        recurrent_replay = False
        pos = recurrent_base + 20
    elif i32(a_buf, recurrent_base + 20) == 40:
        recurrent_replay = True
        pos = recurrent_base + 24
    else:
        raise ValueError("unexpected recurrent state header")
    out["recurrent_replay_serialized"] = recurrent_replay
    r_regions = []
    for il in range(30):
        typ = i32(a_buf, pos)
        row = u64(a_buf, pos + 4)
        pos += 12
        stat = compare_region(a_buf, b_buf, pos, row, typ)
        stat.update({"kind": "R", "layer_index_among_recurrent": il, "row_bytes": row})
        if recurrent_replay and row == 163840:
            # qwen4exp diagnostic layout: three committed conv columns (98304 bytes), then two pending columns
            stat["committed_window"] = compare_region(a_buf, b_buf, pos, 98304, typ)
            stat["pending_tail"] = compare_region(a_buf, b_buf, pos + 98304, row - 98304, typ)
        r_regions.append(stat)
        pos += row
        prow = u64(a_buf, pos)
        if 0 < prow < 10 * 1024 * 1024 and prow % 512 == 0:
            stat = compare_region(a_buf, b_buf, pos + 8, prow, 0)
            stat.update({"kind": "P", "layer_index_among_recurrent": il, "row_bytes": prow})
            r_regions.append(stat)
            pos += 8 + prow

    s_regions = []
    for il in range(30):
        typ = i32(a_buf, pos)
        row = u64(a_buf, pos + 4)
        pos += 12
        stat = compare_region(a_buf, b_buf, pos, row, typ)
        stat.update({"kind": "S", "layer_index_among_recurrent": il, "row_bytes": row})
        s_regions.append(stat)
        pos += row

    pending_replay = []
    if recurrent_replay:
        for il in range(30):
            for kind in ("SPK", "SPV", "SPGB"):
                row = u64(a_buf, pos)
                pos += 8
                stat = compare_region(a_buf, b_buf, pos, row, 0)
                stat.update({"kind": kind, "layer_index_among_recurrent": il, "row_bytes": row})
                pending_replay.append(stat)
                pos += row

    out["recurrent"] = {
        "R_and_P": r_regions,
        "R_summary": summarize([x for x in r_regions if x["kind"] == "R"]),
        "R_committed_window_summary": summarize([x["committed_window"] for x in r_regions if x["kind"] == "R" and "committed_window" in x]) if any("committed_window" in x for x in r_regions if x["kind"] == "R") else None,
        "R_pending_tail_summary": summarize([x["pending_tail"] for x in r_regions if x["kind"] == "R" and "pending_tail" in x]) if any("pending_tail" in x for x in r_regions if x["kind"] == "R") else None,
        "S": s_regions,
        "S_summary": summarize(s_regions),
        "pending_replay": pending_replay,
        "pending_replay_summary": summarize(pending_replay) if pending_replay else None,
    }

    indexer_base = pos
    idx_data_pos = indexer_base + 8 + cells * 24
    if i32(a_buf, idx_data_pos + 4) != attn_layer_count:
        raise ValueError("unexpected indexer layer count")
    idx_pos = idx_data_pos + 16
    idx_rows = []
    pos = idx_pos
    for il in range(attn_layer_count):
        typ = i32(a_buf, pos)
        row = u64(a_buf, pos + 4)
        pos += 12
        if row != idx_row_bytes:
            raise ValueError(f"unexpected indexer K{il} row size {row}")
        stat = compare_region(a_buf, b_buf, pos, cells * row, typ)
        stat["layer_index"] = il
        idx_rows.append(stat)
        pos += cells * row
    idx_end = pos
    out["indexer"] = {"K": {"layers": idx_rows, "summary": summarize(idx_rows)}, "V": "ABSENT_IN_MEASURED_INDEXER_STATE"}
    out["layout"] = {
        "attention_end": recurrent_base,
        "recurrent_replay_serialized": recurrent_replay,
        "recurrent_end": indexer_base,
        "indexer_end": idx_end,
        "indexer_suffix_bytes": len(a_buf) - indexer_base,
        "unparsed_tail_bytes": len(a_buf) - idx_end,
    }
    Path(args.output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": args.output_json, "state_bytes": len(a_buf)}))


if __name__ == "__main__":
    main()
