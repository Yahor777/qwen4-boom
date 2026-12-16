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
IQ2_VARIANTS = ("iq2mix", "iq2flat", "iq2f16", "iq2rupl")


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


def without_mtp(reader, header):
    # b13368 expects per-layer arrays to match block_count, including nextn layers.
    active = [t for t in reader.tensors if not t.name.startswith("blk.40.")]
    if len(active) != 881 or len(active) == len(reader.tensors):
        raise ValueError("Unexpected Qwen4 MTP layout")
    if any(not t.name.startswith("blk.40.") for t in reader.tensors[len(active):]):
        raise ValueError("MTP must be the last block")
    del header[reader.tensors[len(active)].field.offset:]
    for key, fmt, value in [("GGUF.tensor_count", "<Q", len(active)),
                            ("split.tensors.count", "<i", len(active) + 1),
                            ("qwen4exp.block_count", "<I", 40),
                            ("qwen4exp.nextn_predict_layers", "<I", 0)]:
        part = reader.fields[key].parts[-1]
        struct.pack_into(fmt, header, part.ctypes.data - reader.data.ctypes.data, value)
    fields = [reader.fields["qwen4exp.attention." + key] for key in ("recurrent_layers", "compress_ratios")]
    for field in sorted(fields, key=lambda f: f.offset, reverse=True):
        if len(field.contents()) != 41:
            raise ValueError(field.name)
        count = field.parts[4]
        struct.pack_into("<Q", header, count.ctypes.data - reader.data.ctypes.data, 40)
        end = field.parts[-1]
        at = end.ctypes.data - reader.data.ctypes.data
        del header[at:at + end.nbytes]
    header.extend(bytes(-len(header) % reader.alignment))
    return header


def rupl_scores(selection):
    with np.load(ROOT / "A/routes-pilot96.npz") as routes:
        domains = routes["domains"].tolist()
        mass = routes["stats"][[domains.index(d) for d in ("ru", "pl")], :, 2, :]
    normalized = mass / mass.sum(2, keepdims=True)
    return np.take_along_axis(normalized.mean(0), np.array(selection["experts"]), axis=1)


def mix_types(reader, scores, variant="iq2mix"):
    if scores.shape != (40, 96) or reader.fields["qwen4exp.expert_count"].contents() != 96:
        raise ValueError("IQ2mix requires the REAP96 selection")
    # A single GGUF expert bank has one type. Protect down projections where
    # the retained experts account for the most domain-normalized REAP mass.
    order = np.argsort(-scores.sum(1), kind="stable")
    overrides = {}
    for i, layer in enumerate(order[:5]):
        overrides[f"blk.{layer}.ffn_down_exps.weight"] = [Q.IQ3_XXS, Q.IQ2_S, Q.IQ2_XS, Q.IQ2_XS, Q.IQ2_XS][i]
    for layer in order[-4:]:
        overrides[f"blk.{layer}.ffn_gate_exps.weight"] = Q.IQ1_S
    targets = {}
    for tensor in reader.tensors:
        name = tensor.name
        if name.startswith("blk.40."):
            continue
        if "_exps.weight" in name:
            typ = overrides.get(name, Q.IQ2_XXS) if variant in ("iq2mix", "iq2rupl") else Q.IQ2_XXS
        elif name.endswith(".ffn_gate_inp.weight"):
            typ = Q.F16 if variant == "iq2f16" else Q.Q6_K
        elif tensor.tensor_type != Q.Q8_0 or tensor.shape[0] % 256:
            typ = tensor.tensor_type
        elif name == "token_embd.weight":
            typ = Q.Q3_K
        elif ".hc_" in name:
            typ = Q.IQ3_XXS
        else:
            typ = Q.Q4_K
        targets[name] = typ
    return targets


def layout(reader, variant, targets=None):
    header = bytearray(reader.data[:reader.data_offset])
    offset = 0
    plan = []
    for tensor in reader.tensors:
        if targets is not None and tensor.name not in targets:
            continue
        target = targets[tensor.name] if targets is not None else kind(tensor, variant)
        block, width = gguf.GGML_QUANT_SIZES[target]
        size = tensor.n_elements // block * width
        dtype, pos = tensor.field.parts[-2:]
        struct.pack_into("<I", header, dtype.ctypes.data - reader.data.ctypes.data, int(target))
        struct.pack_into("<Q", header, pos.ctypes.data - reader.data.ctypes.data, offset)
        plan.append((tensor, target, size, offset))
        offset += size + (-size % reader.alignment)
    file_type = reader.fields["general.file_type"].parts[-1]
    # llama_ftype (b13368) differs from ggml_type for IQ3_XXS.
    ftype = 19 if variant in IQ2_VARIANTS else {"k": 10, "iq": 23}[variant]
    struct.pack_into("<I", header, file_type.ctypes.data - reader.data.ctypes.data, ftype)
    if variant in IQ2_VARIANTS:
        header = without_mtp(reader, header)
    plan = [(tensor, typ, size, len(header) + at) for tensor, typ, size, at in plan]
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
        values = np.ascontiguousarray(gguf.dequantize(data, tensor.tensor_type), dtype=np.float32)
        output = np.empty((len(data), width // block * byte_size), np.uint8)
        ptr = None if weights is None else weights[group].ctypes.data
        written = kernel(int(target), values.ctypes.data, output.ctypes.data, 0, len(data), width, ptr)
        if written != output.nbytes:
            raise ValueError(tensor.name)
        return output

    locations = ((i, start) for i in range(len(groups)) for start in range(0, rows, 256))
    for output in pool.map(chunk, locations):
        write(stream, output)


def check_calibration(matrix, plan, tokens):
    for tensor, *_ in plan:
        if "_exps.weight" not in tensor.name:
            continue
        counts = matrix[tensor.name + ".counts"].ravel()
        if len(counts) != tensor.shape[2] or (counts <= 0).any() or counts.sum() != 8 * tokens:
            raise ValueError("Incomplete routing data for " + tensor.name)


def check_layout(path, header, plan):
    result = gguf.GGUFReader(str(path))
    if bytes(result.data[:result.data_offset]) != header:
        raise ValueError("Unexpected GGUF header")
    for actual, (tensor, typ, size, at) in zip(result.tensors, plan, strict=True):
        if (actual.name, actual.tensor_type, actual.n_bytes, actual.data_offset) != (tensor.name, typ, size, at):
            raise ValueError("Invalid layout for " + tensor.name)
    if result.tensors[-1].data_offset + result.tensors[-1].n_bytes != len(result.data):
        raise ValueError("Unexpected file length")


def quant_kernel():
    kernel = c.CDLL(str(ROOT / "B/cuda/ggml-base.dll")).ggml_quantize_chunk
    kernel.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_int64, c.c_int64, c.c_int64, c.c_void_p]
    kernel.restype = c.c_size_t
    return kernel


def quantize(variant, dry, distilled=False, long_run=False):
    prefix = "kd64"
    if variant in IQ2_VARIANTS:
        prefix = "kd96" if distilled else "reap96"
        if long_run:
            prefix = "long96"
    elif distilled or long_run:
        raise ValueError("KD96 requires an IQ2 layout")
    source = OUT / f"{prefix}-Q8_0-00001-of-00002.gguf"
    reader = gguf.GGUFReader(str(source))
    targets = None
    if variant in IQ2_VARIANTS:
        selection = json.loads((OUT / "reap96.json").read_bytes())
        scores = rupl_scores(selection) if variant == "iq2rupl" else np.array(selection["scores"])
        targets = mix_types(reader, scores, variant)
    header, plan = layout(reader, variant, targets)
    if dry:
        return
    matrix_path = OUT / f"{prefix}-imatrix.gguf"
    calibration = gguf.GGUFReader(str(matrix_path))
    if calibration.fields["imatrix.chunk_count"].contents() != 300:
        raise ValueError("Incomplete imatrix")
    matrix = {t.name: t.data for t in calibration.tensors}
    if targets:
        check_calibration(matrix, plan, 300 * calibration.fields["imatrix.chunk_size"].contents())
    kernel = quant_kernel()
    reuse = {}
    if variant == "iq2rupl":
        # Reuse the matching banks only after checking both source files.
        metadata = json.loads((OUT / f"{prefix}-iq2mix.json").read_bytes())
        previous = OUT / f"{prefix}-iq2mix-00001-of-00002.gguf"
        for path in (matrix_path, source, previous):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != metadata[path.name]["sha256"]:
                    raise ValueError(path)
        reuse = {t.name: t for t in gguf.GGUFReader(str(previous)).tensors}
    target = OUT / f"{prefix}-{variant}-00001-of-00002.gguf"
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as stream, ThreadPoolExecutor(14) as pool:
        write(stream, header)
        for i, (tensor, typ, size, at) in enumerate(plan):
            stream.write(bytes(at - stream.tell()))
            if typ == tensor.tensor_type:
                write(stream, tensor.data)
            elif tensor.name in reuse and reuse[tensor.name].tensor_type == typ:
                write(stream, reuse[tensor.name].data)
            elif typ == Q.F16 and tensor.tensor_type == Q.F32:
                write(stream, tensor.data.astype(np.float16))
            else:
                convert(pool, kernel, stream, tensor, typ, matrix)
            if stream.tell() != at + size:
                raise ValueError(tensor.name)
            if i % 20 == 0:
                print(i, tensor.name, stream.tell(), flush=True)
    check_layout(tmp, header, plan)
    ple = source.with_name(source.name.replace("00001-of", "00002-of"))
    link = target.with_name(target.name.replace("00001-of", "00002-of"))
    if not link.exists():
        os.link(ple, link)
    if not link.samefile(ple):
        raise ValueError("Wrong PLE")
    tmp.replace(target)
    report = {}
    if targets:
        report["types"] = {name: typ.name for name, typ in targets.items() if "_exps." in name}
    for path in (matrix_path, source, target):
        with path.open("rb") as stream:
            report[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    (OUT / f"{prefix}-{variant}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["k", "iq", *IQ2_VARIANTS])
    parser.add_argument("--dry", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--distilled", action="store_true", help="Use KD96 and its imatrix")
    source.add_argument("--long-run", action="store_true", help="Use long96 and its imatrix")
    args = parser.parse_args()
    quantize(args.variant, args.dry, args.distilled, args.long_run)
