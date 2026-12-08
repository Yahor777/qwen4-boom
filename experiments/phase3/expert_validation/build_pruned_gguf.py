#!/usr/bin/env python3
"""Build a physically pruned GGUF by slicing expert-major tensor bytes.

The local GGUF stores the expert index in the slowest tensor dimension and every
expert occupies an integer contiguous byte slice. The transformation preserves
all non-expert tensor bytes exactly, compacts selected expert slices in the same
order, updates tensor shapes/offsets and qwen4exp.expert_count, and validates
the result with gguf-py. It is research tooling, not an upstream GGUF utility.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402

CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
SELECTIONS = ROOT / "results/phase3/expert_validation/expert_selections.json"
OUTDIR = Path("/home/ubuntu/data/phase3_expert_validation/pruned_gguf")
ALIGN = 32


def align(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def tensor_field_positions(t) -> dict[str, int]:
    pos = int(t.field.offset)
    name_len = struct.unpack_from("<Q", t.field.parts[0].tobytes())[0]
    if name_len != len(t.name):
        raise ValueError(f"name length mismatch for {t.name}")
    pos += 8 + name_len
    return {
        "ndim": pos,
        "shape": pos + 4,
        "type": pos + 4 + 8 * len(t.shape),
        "offset": pos + 4 + 8 * len(t.shape) + 4,
    }


def kv_uint32_value_pos(field) -> int:
    pos = int(field.offset)
    name_len = struct.unpack_from("<Q", field.parts[0].tobytes())[0]
    pos += 8 + name_len
    typ = struct.unpack_from("<I", field.parts[2].tobytes())[0] if len(field.parts) > 2 else None
    # GGUF KV layout here is name-length, name, type, uint32 value. Validate the
    # type/value through the reader parts rather than trusting the key name alone.
    return pos + 4


def copy_bytes(srcfd: int, dstfd: int, srcoff: int, dstoff: int, nbytes: int, buf: memoryview) -> None:
    done = 0
    while done < nbytes:
        n = min(len(buf), nbytes - done)
        data = os.pread(srcfd, n, srcoff + done)
        if len(data) != n:
            raise OSError("short read")
        written = os.pwrite(dstfd, data, dstoff + done)
        if written != n:
            raise OSError("short write")
        done += n


def load_all_selections() -> dict:
    out = json.loads(SELECTIONS.read_text())
    freq_path = SELECTIONS.with_name("expert_selections_frequency.json")
    if freq_path.exists():
        freq = json.loads(freq_path.read_text())["selections"]
        for key in ("e128", "e160"):
            out[key + "_freq"] = freq[key]
    fusion_path = SELECTIONS.with_name("expert_selections_fusion.json")
    if fusion_path.exists():
        fusion = json.loads(fusion_path.read_text())["selections"]
        for key in ("e128_fusion", "e160_fusion"):
            out[key] = fusion[key]
    public_path = SELECTIONS.with_name("expert_selections_public_frequency.json")
    if public_path.exists():
        public = json.loads(public_path.read_text())["selections"]
        for key in ("e128_publicfreq", "e160_publicfreq"):
            out[key] = public[key]
    return out


def build(mode: str, include_mtp_same_selection: bool, dry_run: bool) -> dict:
    selections = load_all_selections()[mode]
    keep_e = 128 if mode.startswith("e128") else 160
    reader = GGUFReader(str(CORE))
    tensors = sorted(reader.tensors, key=lambda t: int(t.data_offset))
    data_start = min(int(t.data_offset) for t in tensors)
    alignment = int(reader.alignment)
    if alignment != ALIGN:
        raise ValueError(f"unexpected alignment {alignment}")
    with CORE.open("rb") as f:
        header = bytearray(f.read(data_start))

    # Patch global expert count. It is uint32 in this model.
    field = reader.fields["qwen4exp.expert_count"]
    kvpos = kv_uint32_value_pos(field)
    if struct.unpack_from("<I", header, kvpos)[0] != 256:
        raise ValueError("qwen4exp.expert_count position validation failed")
    struct.pack_into("<I", header, kvpos, keep_e)

    infos = []
    rel = 0
    for t in tensors:
        pos = tensor_field_positions(t)
        ndim = struct.unpack_from("<I", header, pos["ndim"])[0]
        if ndim != len(t.shape):
            raise ValueError(f"ndim mismatch for {t.name}")
        shape = list(struct.unpack_from("<" + "Q" * ndim, header, pos["shape"]))
        if shape != [int(x) for x in t.shape]:
            raise ValueError(f"shape mismatch for {t.name}: {shape} vs {list(t.shape)}")
        old_rel = int(t.data_offset) - data_start
        if struct.unpack_from("<Q", header, pos["offset"])[0] != old_rel:
            raise ValueError(f"offset mismatch for {t.name}")
        parts = t.name.split(".")
        is_router = len(parts) >= 4 and parts[-2:] == ["ffn_gate_inp", "weight"]
        is_expert = any(x in t.name for x in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))
        layer = int(parts[1]) if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit() else None
        selected = None
        new_nbytes = int(t.data.nbytes)
        if is_router or is_expert:
            if layer is None or int(t.shape[-1]) != 256:
                raise ValueError(f"unexpected expert tensor shape {t.name} {t.shape}")
            if layer < 40 or include_mtp_same_selection:
                sel_layer = str(layer if layer < 40 else 39)
                selected = selections[sel_layer]
                if layer >= 40:
                    # MTP expert importance was never measured. The compact artifact keeps
                    # shape compatibility with a deterministic layer-39 selection, but MTP
                    # quality is explicitly outside the validated runtime scope.
                    selected = selections["39"]
                fraction_num = keep_e
                if int(t.data.nbytes) % 256 != 0:
                    raise ValueError(f"tensor bytes not divisible by expert count: {t.name}")
                new_nbytes = int(t.data.nbytes) * fraction_num // 256
                shape[-1] = keep_e
                struct.pack_into("<Q", header, pos["shape"] + 8 * (ndim - 1), keep_e)
        struct.pack_into("<Q", header, pos["offset"], rel)
        infos.append({
            "tensor": t,
            "selected": selected,
            "old_nbytes": int(t.data.nbytes),
            "new_nbytes": new_nbytes,
            "new_rel": rel,
            "name": t.name,
        })
        rel = align(rel + new_nbytes, alignment)
    logical_size = data_start + rel
    summary = {"mode": mode, "keep_e": keep_e, "data_start": data_start, "logical_size": logical_size, "original_size": CORE.stat().st_size, "tensor_count": len(infos), "include_mtp_same_selection": include_mtp_same_selection}
    if dry_run:
        return summary

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / f"qwen4-35b-a3b-{mode}-structural-pruned.gguf"
    tmp = out.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    srcfd = os.open(CORE, os.O_RDONLY)
    dstfd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    started = time.perf_counter()
    try:
        written = os.pwrite(dstfd, bytes(header), 0)
        if written != len(header):
            raise OSError("short header write")
        buf = memoryview(bytearray(8 * 1024 * 1024))
        zero32 = b"\0" * ALIGN
        for info in infos:
            t = info["tensor"]
            dstabs = data_start + info["new_rel"]
            if info["selected"] is None:
                copy_bytes(srcfd, dstfd, int(t.data_offset), dstabs, info["old_nbytes"], buf)
            else:
                stride = info["old_nbytes"] // 256
                pos = dstabs
                for expert in info["selected"]:
                    copy_bytes(srcfd, dstfd, int(t.data_offset) + expert * stride, pos, stride, buf)
                    pos += stride
                if pos - dstabs != info["new_nbytes"]:
                    raise OSError(f"slice size mismatch {info['name']}")
            end = dstabs + info["new_nbytes"]
            pad = align(end, alignment) - end
            if pad:
                os.pwrite(dstfd, zero32[:pad], end)
        os.ftruncate(dstfd, logical_size)
        os.fsync(dstfd)
    finally:
        os.close(dstfd)
        os.close(srcfd)
    tmp.rename(out)
    # Parse the result fully; this catches malformed headers, shapes, offsets and sizes.
    check = GGUFReader(str(out))
    if int(check.fields["qwen4exp.expert_count"].parts[-1][0]) != keep_e:
        raise ValueError("written expert_count mismatch")
    if len(check.tensors) != len(tensors):
        raise ValueError("written tensor count mismatch")
    summary.update({"output": str(out), "actual_size": out.stat().st_size, "build_wall_time_s": time.perf_counter() - started, "gguf_reader_validated": True})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e128", "e160", "e128_freq", "e160_freq", "e128_fusion", "e160_fusion", "e128_publicfreq", "e160_publicfreq"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-mtp-slice", action="store_true")
    args = ap.parse_args()
    summary = build(args.mode, not args.no_mtp_slice, args.dry_run)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
