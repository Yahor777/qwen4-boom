"""One reverse sweep over all FFNs, with attention/PLE residual additions held fixed."""
from contextlib import contextmanager
import argparse
import hashlib
import json
import math
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import shutil
import subprocess
import sys

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from distill import Tail, gpu
from layer_capture import arrays, BUFFER_SIZE
from prune_gguf import OUT, ROOT, WEIGHTS
from quant import Q, importance, quant_kernel


@contextmanager
def student(model):
    # llama.cpp and PyTorch link incompatible OpenMP runtimes on Windows.
    # Exchange each block via one named buffer, with a synchronous pipe handshake.
    shared = SharedMemory(create=True, size=BUFFER_SIZE)
    command = [sys.executable, "-B", str(Path(__file__).with_name("layer_capture.py")),
               str(model), shared.name]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def forward(tokens):
                if tokens.shape != (256,) or tokens.dtype != np.int32:
                    raise ValueError("Expected 256 int32 token IDs")
                proc.stdin.write(tokens.tobytes())
                proc.stdin.flush()
                if proc.stdout.readline() != b"ready\n":
                    raise RuntimeError("Activation worker failed")
                return arrays(shared.buf)

            try:
                yield forward
            finally:
                proc.stdin.close()
                proc.wait(timeout=60)
    finally:
        shared.close()
        shared.unlink()


def decode(tensor):
    raw = tensor.data
    if tensor.tensor_type == Q.F32:
        return gpu(raw)
    # Limit the CPU temporaries for IQ tables and the vocabulary matrix.
    rows = raw.reshape(-1, raw.shape[-1])
    result = torch.empty((len(rows), int(tensor.shape[0])), device="cuda", dtype=torch.float16)
    for start in range(0, len(rows), 8192):
        values = gguf.dequantize(rows[start:start + 8192], tensor.tensor_type)
        result[start:start + len(values)].copy_(torch.from_numpy(values))
    return result.reshape(*raw.shape[:-1], -1)


class Replay(Tail):
    def __init__(self, tensors, layer, rank):
        nn.Module.__init__(self)
        self.weights = {}
        self.left = nn.ParameterDict()
        self.right = nn.ParameterDict()
        self.tuned = nn.ParameterDict()
        if layer is None:
            for key in ("output", "output_hc_norm", "output_hc_up", "output_hc_down"):
                self.weights[key] = decode(tensors[key + ".weight"])
            return
        prefix = f"blk.{layer}."
        for name, tensor in tensors.items():
            key = name.removeprefix(prefix)
            if name.startswith(prefix) and key.startswith(("hc_ffn_", "ffn_")):
                self.weights[key.removesuffix(".weight")] = decode(tensor)
        for key in ("ffn_gate_inp", "hc_ffn_norm"):
            self.tuned[key] = nn.Parameter(self.weights[key].float().clone())
        key = "ffn_down_shexp"
        rows, width = self.weights[key].shape
        self.left[key] = nn.Parameter(torch.zeros(rows, rank, device="cuda"))
        self.right[key] = nn.Parameter(torch.randn(rank, width, device="cuda") / math.sqrt(width))


def teacher(domain, block):
    with np.load(ROOT / "A" / f"teacher-{domain}-{block}.npz") as data:
        return data["ids"], gpu(data["top"]).long(), gpu(data["values"]).log_softmax(-1)


def loss(logits, indices, reference):
    student = logits.log_softmax(-1).gather(1, indices)
    return F.kl_div(student, reference, log_target=True, reduction="batchmean")


def collect(forward, head, train_blocks):
    records = []
    train = {}
    valid = {}
    for block in [3, *range(train_blocks)]:
        for domain in WEIGHTS:
            tokens, ids, target = teacher(domain, block)
            tensors = forward(tokens)
            logits = gpu(tensors["logits"])
            if block == 3:
                valid[domain] = loss(logits, ids, target).item()
                continue
            residual = gpu(tensors["l_last-39"]).requires_grad_()
            mixed, _ = head.mix(residual, "output_hc")
            cosine = F.cosine_similarity(mixed, gpu(tensors["result_norm"])).mean().item()
            if not cosine > 0.99:
                raise ValueError(f"Output mixer mismatch: {cosine}")
            # Use actual llama.cpp logits in the KL and the dequantized LM head for its VJP.
            logits.requires_grad_()
            value = loss(logits, ids, target)
            value.backward()
            mixed.backward((logits.grad.half() @ head.weights["output"]).float())
            train[f"{domain}-{block}"] = value.item()
            outputs = [tensors[f"ffn_out-{i}"].copy() for i in range(40)] if not records else None
            records.append(dict(
                outputs=outputs,
                grad=residual.grad.cpu(),
                inputs=[tensors[f"hc_combine-{i}"].copy() for i in range(40)],
                routes=[tensors[f"ffn_moe_topk-{i}"].copy() for i in range(40)]))
            print(domain, block, value.item(), cosine, flush=True)
    return records, dict(train=train, valid=valid)


def sweep(tensors, records, rank, step):
    updates = {}
    trace = []
    for layer in reversed(range(40)):
        local = Replay(tensors, layer, rank)
        for row in records:
            x = gpu(row["inputs"].pop()).requires_grad_()
            routes = gpu(row["routes"].pop()).long()
            mixed, inject = local.mix(x, "hc_ffn")
            ffn = local.ffn(mixed, routes)
            if row["outputs"] is not None:
                actual = gpu(row["outputs"].pop())
                cosine = F.cosine_similarity(ffn.detach(), actual).mean().item()
                if not cosine > 0.98:
                    raise ValueError(f"FFN replay mismatch at layer {layer}: {cosine}")
            result = x + inject * ffn.unsqueeze(1)
            result.backward(row["grad"].cuda())
            # Only the residual identity crosses the frozen attention and PLE branches.
            row["grad"] = x.grad.cpu()
        norms = {}
        with torch.no_grad():
            for key, param in local.named_parameters():
                grad = param.grad / len(records)
                norms[key] = grad.norm().item()
                if not math.isfinite(norms[key]):
                    raise ValueError(f"Nonfinite gradient at {layer}: {key}")
                # The first LoRA step has zero gradient on the random right factor.
                if key.startswith("right."):
                    continue
                if not norms[key]:
                    raise ValueError(f"Missing gradient at {layer}: {key}")
                rate = step * (4 if key.endswith("hc_ffn_norm") else 1)
                param.sub_(rate * grad / grad.square().mean().sqrt())
            for key in (*local.tuned, *local.left):
                updates[f"blk.{layer}.{key}.weight"] = local.matrix(key).cpu().numpy()
        trace.append(dict(layer=layer, norms=norms, ffn_cosine=cosine))
        print(layer, norms, flush=True)
        del local
    return updates, trace


def merge(source, target, tensors, updates, imatrix):
    matrix = {t.name: t.data for t in gguf.GGUFReader(str(imatrix)).tensors}
    kernel = quant_kernel()
    tmp = target.with_suffix(".partial")
    shutil.copyfile(source, tmp)
    with tmp.open("r+b") as stream:
        for name, value in updates.items():
            tensor = tensors[name]
            if not np.isfinite(value).all():
                raise ValueError(name)
            if tensor.tensor_type == Q.F32:
                data = value
            else:
                rows, width = value.shape
                weights = importance(matrix, name, width)
                ptr = None if weights is None else weights.ctypes.data
                data = np.empty_like(tensor.data)
                size = kernel(int(tensor.tensor_type), value.ctypes.data, data.ctypes.data,
                              0, rows, width, ptr)
                if size != data.nbytes:
                    raise ValueError(name)
            if data.nbytes != tensor.n_bytes:
                raise ValueError(name)
            stream.seek(tensor.data_offset)
            stream.write(data.tobytes())
    ple = source.with_name(source.name.replace("00001-of", "00002-of"))
    link = target.with_name(target.name.replace("00001-of", "00002-of"))
    if not link.exists():
        os.link(ple, link)
    if not link.samefile(ple):
        raise ValueError("Wrong PLE")
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="reap96-iq2mix")
    parser.add_argument("--imatrix", default="reap96-imatrix.gguf")
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--step", type=float, default=0.00015)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    source = OUT / f"{args.source}-00001-of-00002.gguf"
    name = f"{args.source}-kd40"
    target = OUT / f"{name}-00001-of-00002.gguf"
    report = OUT / f"{name}.json"
    if args.validate:
        result = json.loads(report.read_bytes())
        valid = {}
        with student(target) as forward:
            for domain in WEIGHTS:
                tokens, ids, reference = teacher(domain, 3)
                valid[domain] = loss(gpu(forward(tokens)["logits"]), ids, reference).item()
        result["merged_valid"] = valid
        with target.open("rb") as stream:
            result["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        result["bytes"] = target.stat().st_size
        print(result["valid"], valid)
    else:
        tensors = {t.name: t for t in gguf.GGUFReader(str(source)).tensors}
        with student(source) as forward:
            records, result = collect(forward, Replay(tensors, None, args.rank), args.blocks)
        updates, trace = sweep(tensors, records, args.rank, args.step)
        result.update(trace=trace, options=vars(args), peak_torch_bytes=torch.cuda.max_memory_allocated())
        merge(source, target, tensors, updates, OUT / args.imatrix)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
