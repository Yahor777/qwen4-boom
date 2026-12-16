"""Quantize the main shard with b13368 ggml kernels, sharing the original mmap PLE."""
import argparse
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import struct

import gguf
import numpy as np

from prune_gguf import OUT, ROOT, write

Q = gguf.GGMLQuantizationType
LIMIT = int(4.3 * 2**30)


def kind(tensor, variant):
    name = tensor.name
    if tensor.tensor_type != Q.Q8_0 or tensor.shape[0] % 256:
        return tensor.tensor_type
    if "_exps.weight" in name:
        if name.startswith("blk.40."):
            return Q.Q2_K
        if "gate_exps" in name or name == "blk.0.ffn_up_exps.weight":
            return Q.Q2_K
        if variant == "iq":
            return Q.IQ3_XXS
        return Q.Q3_K if "down_exps" in name else Q.Q2_K
    if name == "token_embd.weight":
        return Q.Q3_K
    if "_shexp" in name:
        return Q.Q5_K
    return Q.Q4_K


def layout(reader, variant):
    header = bytearray(reader.data[:reader.data_offset])
    offset = 0
    plan = []
    for tensor in reader.tensors:
        target = kind(tensor, variant)
        block, width = gguf.GGML_QUANT_SIZES[target]
        size = tensor.n_elements // block * width
        dtype, pos = tensor.field.parts[-2:]
        struct.pack_into("<I", header, dtype.ctypes.data - reader.data.ctypes.data, int(target))
        struct.pack_into("<Q", header, pos.ctypes.data - reader.data.ctypes.data, offset)
        plan.append((tensor, target, size, len(header) + offset))
        offset += size + (-size % reader.alignment)
    file_type = reader.fields["general.file_type"].parts[-1]
    # llama_ftype (b13368) differs from ggml_type for IQ3_XXS.
    struct.pack_into("<I", header, file_type.ctypes.data - reader.data.ctypes.data, 23 if variant == "iq" else 10)
    total = len(header) + offset
    print(variant, total, total / 2**30, flush=True)
    if total > LIMIT:
        raise ValueError("Main shard exceeds budget")
    return header, plan


def importance(matrix, name, width):
    if name + ".counts" not in matrix:
        return None
    counts = matrix[name + ".counts"].reshape(-1, 1)
    sums = matrix[name + ".in_sum2"].reshape(-1, width)
    values = np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0)
    if not np.isfinite(values).all():
        raise ValueError(name)
    return values


def convert(pool, kernel, stream, tensor, target, matrix):
    width = int(tensor.shape[0])
    rows = int(tensor.shape[1])
    block, byte_size = gguf.GGML_QUANT_SIZES[target]
    weights = importance(matrix, tensor.name, width)
    groups = tensor.data.reshape(-1, rows, tensor.data.shape[-1])
    if weights is not None and len(weights) != len(groups):
        raise ValueError(tensor.name)
    if weights is None and "_exps" in tensor.name and not tensor.name.startswith("blk.40."):
        raise ValueError("Missing expert calibration " + tensor.name)

    def chunk(location):
        group, start = location
        data = groups[group, start:start + 256]
        values = np.ascontiguousarray(gguf.dequantize(data, Q.Q8_0), dtype=np.float32)
        output = np.empty((len(data), width // block * byte_size), np.uint8)
        ptr = None if weights is None else weights[group].ctypes.data
        written = kernel(int(target), values.ctypes.data, output.ctypes.data, 0, len(data), width, ptr)
        if written != output.nbytes:
            raise ValueError(tensor.name)
        return output

    locations = ((i, start) for i in range(len(groups)) for start in range(0, rows, 256))
    for output in pool.map(chunk, locations):
        write(stream, output)


def quantize(variant, dry):
    source = OUT / "kd64-Q8_0-00001-of-00002.gguf"
    reader = gguf.GGUFReader(str(source))
    header, plan = layout(reader, variant)
    if dry:
        return
    matrix_path = OUT / "kd64-imatrix.gguf"
    matrix = {t.name: t.data for t in gguf.GGUFReader(str(matrix_path)).tensors}
    kernel = c.CDLL(str(ROOT / "B/cuda/ggml-base.dll")).ggml_quantize_chunk
    kernel.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_int64, c.c_int64, c.c_int64, c.c_void_p]
    kernel.restype = c.c_size_t
    target = OUT / f"kd64-{variant}-00001-of-00002.gguf"
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as stream, ThreadPoolExecutor(14) as pool:
        write(stream, header)
        for i, (tensor, typ, size, at) in enumerate(plan):
            stream.write(bytes(at - stream.tell()))
            if typ == tensor.tensor_type:
                write(stream, tensor.data)
            else:
                convert(pool, kernel, stream, tensor, typ, matrix)
            if stream.tell() != at + size:
                raise ValueError(tensor.name)
            if i % 20 == 0:
                print(i, tensor.name, stream.tell(), flush=True)
    ple = source.with_name(source.name.replace("00001-of", "00002-of"))
    link = target.with_name(target.name.replace("00001-of", "00002-of"))
    if not link.exists():
        os.link(ple, link)
    if not link.samefile(ple):
        raise ValueError("Wrong PLE")
    tmp.replace(target)
    report = {}
    for path in (matrix_path, source, target):
        with path.open("rb") as stream:
            report[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    (OUT / f"kd64-{variant}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["k", "iq"])
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    quantize(args.variant, args.dry)
