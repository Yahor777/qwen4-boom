"""Slice a split Q8_0 Qwen4 GGUF using domain-normalized REAP mass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import gguf
import numpy as np

ROOT = Path(os.getenv("SQUEEZE_A", "C:/squeeze/A")).parent
OUT = ROOT / "C"
WEIGHTS = {"en": 1, "ru": 2, "pl": 2, "code": 2, "math": 1}


def selection(keep, blocks):
    combined = np.zeros((40, 256))
    for name, weight in WEIGHTS.items():
        mass = sum(np.load(ROOT / "A" / f"teacher-{name}-{i}.npz")["reap"] for i in range(blocks))
        combined += weight * mass / mass.sum(axis=1, keepdims=True)
    indices = np.argsort(-combined, axis=1, kind="stable")[:, :keep]
    return np.sort(indices, axis=1)


def write(stream, data):
    data = memoryview(data).cast("B")
    for start in range(0, len(data), 262144):
        stream.write(data[start:start + 262144])


def route_selection(path, keep):
    with np.load(path) as sample:
        tokens = sample["tokens"]
        mass = sample["stats"][:, :, 2]
        domains = sample["domains"].tolist()
    if not (tokens > 0).all() or not np.isfinite(mass).all() or mass.min() < 0:
        raise ValueError("Incomplete routing scores")
    weights = {**WEIGHTS, "chat": 2, "long": 1}
    normalized = mass / mass.sum(axis=2, keepdims=True)
    combined = np.average(normalized, axis=0, weights=[weights[d] for d in domains])
    indices = np.argsort(-combined, axis=1, kind="stable")[:, :keep]
    selection = np.sort(indices, axis=1)
    return selection, dict(tokens=dict(zip(domains, tokens.tolist())), weights=weights,
                           scores=np.take_along_axis(combined, selection, axis=1).tolist())


def prune(source, target, indices):
    reader = gguf.GGUFReader(str(source))
    header = bytearray(reader.data[:reader.data_offset])
    keep = indices.shape[1]
    count = reader.fields["qwen4exp.expert_count"]
    if count.contents() != 256 or reader.fields["qwen4exp.expert_used_count"].contents() != 8:
        raise ValueError("Expected original Qwen4-35B-A3B")
    struct.pack_into("<I", header, count.parts[-1].ctypes.data - reader.data.ctypes.data, keep)
    tensors = []
    offset = 0
    for tensor in reader.tensors:
        rows = None
        size = tensor.n_bytes
        dims, _, pos = tensor.field.parts[-3:]
        if tensor.name.endswith(("_exps.weight", ".ffn_gate_inp.weight")):
            if dims[-1] != 256:
                raise ValueError(tensor.name)
            layer = int(tensor.name.split(".")[1])
            # The unused MTP block has no routing statistics.
            rows = indices[layer] if layer < 40 else np.arange(keep)
            size = size // 256 * keep
            struct.pack_into("<Q", header, dims.ctypes.data - reader.data.ctypes.data + dims.nbytes - 8, keep)
        struct.pack_into("<Q", header, pos.ctypes.data - reader.data.ctypes.data, offset)
        tensors.append((tensor, rows, offset))
        offset += size + (-size % reader.alignment)
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as stream:
        write(stream, header)
        for tensor, rows, pos in tensors:
            stream.write(bytes(len(header) + pos - stream.tell()))
            if rows is None:
                write(stream, tensor.data)
            else:
                for row in rows:
                    write(stream, tensor.data[row])
    ple = source.with_name(source.name.replace("00001-of", "00002-of"))
    link = target.with_name(target.name.replace("00001-of", "00002-of"))
    if not link.exists():
        os.link(ple, link)
    if not link.samefile(ple):
        raise ValueError("Unexpected PLE shard")
    tmp.replace(target)
    with target.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(target), bytes=target.stat().st_size, sha256=sha, ple=str(link))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=int, default=64, choices=range(64, 129))
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--blocks", type=int, default=3)
    args = parser.parse_args()
    if args.routes:
        chosen, stats = route_selection(args.routes, args.keep)
    else:
        chosen = selection(args.keep, args.blocks)
        stats = dict(blocks=args.blocks, weights=WEIGHTS)
    name = f"reap{args.keep}"
    source = ROOT / "B/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    target = OUT / f"{name}-Q8_0-00001-of-00002.gguf"
    report = prune(source, target, chosen)
    print(report)
    report.update(experts=chosen.tolist(), **stats)
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
