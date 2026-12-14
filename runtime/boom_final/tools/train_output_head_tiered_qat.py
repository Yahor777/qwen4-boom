#!/usr/bin/env python3
"""Frequency-tiered output-head quantization screen with downstream teacher-logit distillation.

This is a bounded PyTorch experiment, not a runtime implementation. Hidden states come
from real production-artifact student forward passes; the loss is full-vocabulary
teacher-softmax cross entropy/KL from simultaneously captured compressed logits.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_qcap import iter_qcap, sha256_file


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class QlogStream:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != b"_logits_":
                raise ValueError(f"bad logits magic {magic!r}")
            self.n_ctx = struct.unpack("<i", f.read(4))[0]
            self.n_vocab = struct.unpack("<i", f.read(4))[0]
            self.n_chunk_file = struct.unpack("<i", f.read(4))[0]
            self.tokens = np.frombuffer(f.read(4 * self.n_chunk_file * self.n_ctx), dtype="<i4").copy()
            self.data_offset = f.tell()
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.rows_per_chunk = self.n_ctx - 1 - self.n_ctx // 2
        nbytes = os.path.getsize(path) - self.data_offset
        if nbytes % (self.nv * 2):
            raise ValueError("trailing bytes in qlog")
        self.n_rows = nbytes // (self.nv * 2)
        self.n_chunks = self.n_rows // self.rows_per_chunk
        if self.n_rows % self.rows_per_chunk:
            raise ValueError("qlog rows do not divide rows_per_chunk")
        raw = np.memmap(path, dtype="<u2", mode="r", offset=self.data_offset)
        self.rows = raw.reshape(self.n_rows, self.nv)

    def targets(self):
        first = self.n_ctx // 2
        inputs = []
        targets = []
        for c in range(self.n_chunks):
            base = c * self.n_ctx + first
            inputs.append(self.tokens[base:base + self.rows_per_chunk])
            targets.append(self.tokens[base + 1:base + self.rows_per_chunk + 1])
        return np.concatenate(inputs).astype(np.int64), np.concatenate(targets).astype(np.int64)

    def decode(self, indices):
        rows = self.rows[indices]
        scale_min = rows[:, :4].copy().view("<f4")
        q = rows[:, 4:4 + self.n_vocab].astype(np.float32)
        return q * scale_min[:, 0, None] + scale_min[:, 1, None]


def load_hidden_rows(path, expected_rows):
    blocks = []
    for rec in iter_qcap(path):
        a = rec["array"].reshape(-1, rec["array"].shape[-1])
        if a.shape[0] >= 256:
            blocks.append(a[:255].astype(np.float32, copy=True))
    if not blocks:
        raise ValueError("no qcap output blocks")
    out = np.concatenate(blocks, axis=0)
    if out.shape[0] != expected_rows:
        raise ValueError(f"hidden rows {out.shape[0]} != qlog rows {expected_rows}")
    return out


def load_output_weight(path):
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf.gguf_reader import GGUFReader
    from gguf import dequantize
    reader = GGUFReader(path)
    tensor = next(t for t in reader.tensors if t.name == "output.weight")
    weight = dequantize(tensor.data, tensor.tensor_type)
    return np.asarray(weight, dtype=np.float32), {
        "shape": [int(x) for x in tensor.shape],
        "type": str(tensor.tensor_type),
        "stored_bytes": int(tensor.n_bytes),
    }


def quantize_tail(weight_tail, bits, block):
    n_rows, width = weight_tail.shape
    if width % block:
        raise ValueError("width must divide quantization block")
    nblocks = width // block
    qmax = 2 ** (bits - 1) - 1
    codes = np.empty((n_rows, nblocks, block), dtype=np.int8)
    scales = np.empty((n_rows, nblocks, 1), dtype=np.float32)
    chunk_rows = 4096
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        x = torch.from_numpy(np.ascontiguousarray(weight_tail[start:end])).view(end - start, nblocks, block)
        scale = x.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / float(qmax)
        code = torch.round(x / scale).clamp(-qmax, qmax).to(torch.int8)
        codes[start:end] = code.numpy()
        scales[start:end] = scale.numpy().astype(np.float32)
    return codes, scales


class TieredHead:
    def __init__(self, weight, high_rows, bits, block, device):
        self.device = device
        self.vocab, self.width = weight.shape
        self.bits = bits
        self.block = block
        high_rows = np.asarray(high_rows, dtype=np.int64)
        high_set = np.zeros(self.vocab, dtype=bool)
        high_set[high_rows] = True
        tail_rows = np.flatnonzero(~high_set).astype(np.int64)
        self.perm_np = np.concatenate([high_rows, tail_rows]).astype(np.int64)
        self.pos_np = np.empty(self.vocab, dtype=np.int64)
        self.pos_np[self.perm_np] = np.arange(self.vocab, dtype=np.int64)
        self.perm = torch.from_numpy(self.perm_np).to(device)
        self.pos = torch.from_numpy(self.pos_np).to(device)
        self.n_high = len(high_rows)
        self.n_tail = len(tail_rows)
        self.high_w = torch.from_numpy(np.ascontiguousarray(weight[high_rows])).to(device)
        self.tail_exact = torch.from_numpy(np.ascontiguousarray(weight[tail_rows])).to(device)
        codes_np, scales_np = quantize_tail(weight[tail_rows], bits, block)
        self.codes = torch.from_numpy(codes_np).to(device)
        self.log_scale = torch.nn.Parameter(torch.log(torch.from_numpy(scales_np).to(device).clamp_min(1e-12)))
        self.log_row_scale = torch.nn.Parameter(torch.zeros(self.n_tail, 1, 1, device=device))
        self.qmax = 2 ** (bits - 1) - 1
        nblocks = self.width // block
        self.bytes_fp16_scales = int(self.n_high * 1408 + self.n_tail * (self.width * bits / 8 + nblocks * 2 + 2))
        self.bytes_fp32_scales = int(self.n_high * 1408 + self.n_tail * (self.width * bits / 8 + nblocks * 4 + 4))

    def tail_weight(self):
        return (self.codes.float() * self.log_scale.exp() * self.log_row_scale.exp()).view(self.n_tail, self.width)

    def logits(self, hidden, tail_weight=None):
        tw = self.tail_weight() if tail_weight is None else tail_weight
        lh = hidden @ self.high_w.T
        lt = hidden @ tw.T
        return torch.cat([lh, lt], dim=1)

    def zero_tail_logits(self, hidden):
        z = torch.zeros_like(self.tail_exact)
        return self.logits(hidden, z)

    def exact_logits(self, hidden):
        return self.logits(hidden, self.tail_exact)


def batch_teacher(qlog, indices, perm, device):
    lp = torch.from_numpy(qlog.decode(indices)).to(device)
    return lp[:, perm]


def teacher_logprobs(head, qlog, indices, hidden, perm, device, mode):
    if mode == "exact-head":
        logits = head.exact_logits(hidden)
        return logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    if mode == "qlog":
        lp = batch_teacher(qlog, indices, perm, device).float()
        return lp - torch.logsumexp(lp, dim=-1, keepdim=True)
    raise ValueError(mode)


def evaluate(head, qlog, hidden_np, token_target, device, mode="trained", batch_size=64, teacher_mode="exact-head"):
    hidden_t = torch.from_numpy(hidden_np).to(device)
    n = hidden_np.shape[0]
    kls = []
    nlls = []
    top1 = []
    tail_mass = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            idx = np.arange(start, end)
            h = hidden_t[start:end].float()
            lp_t = teacher_logprobs(head, qlog, idx, h, head.perm, device, teacher_mode).float()
            pt = torch.exp(lp_t)
            if mode == "trained":
                logits = head.logits(h)
            elif mode == "exact":
                logits = head.exact_logits(h)
            elif mode == "zero_tail":
                logits = head.zero_tail_logits(h)
            elif mode == "ptq":
                with torch.no_grad():
                    tw = (head.codes.float() * torch.exp(head.log_scale.detach()) * torch.exp(head.log_row_scale.detach())).view(head.n_tail, head.width)
                logits = head.logits(h, tw)
            else:
                raise ValueError(mode)
            lp_s = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            kl = (pt * (lp_t - lp_s)).sum(dim=1)
            tgt_pos = head.pos[torch.from_numpy(token_target[start:end]).to(device)]
            nll = -lp_s.gather(1, tgt_pos[:, None]).squeeze(1)
            pred_perm = logits.argmax(dim=1)
            pred_orig = head.perm[pred_perm]
            top1.append((pred_orig == torch.from_numpy(token_target[start:end]).to(device)).float().cpu().numpy())
            kls.append(kl.cpu().numpy())
            nlls.append(nll.cpu().numpy())
            tail_mass.append(pt[:, head.n_high:].sum(dim=1).cpu().numpy())
    kls = np.concatenate(kls)
    nlls = np.concatenate(nlls)
    top1 = np.concatenate(top1)
    tail_mass = np.concatenate(tail_mass)
    return {
        "kld_mean": float(kls.mean()),
        "kld_p50": float(np.quantile(kls, 0.5)),
        "kld_p90": float(np.quantile(kls, 0.9)),
        "target_nll_mean": float(nlls.mean()),
        "target_ppl": float(np.exp(nlls.mean())),
        "top1_target_agreement": float(top1.mean()),
        "teacher_tail_mass_mean": float(tail_mass.mean()),
        "teacher_tail_mass_p90": float(np.quantile(tail_mass, 0.9)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-qcap", required=True)
    ap.add_argument("--train-qlog", required=True)
    ap.add_argument("--val-qcap", required=True)
    ap.add_argument("--val-qlog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--high-rows", type=int, default=4096)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--random-partition-control", action="store_true")
    ap.add_argument("--teacher-mode", choices=["exact-head", "qlog"], default="exact-head")
    ap.add_argument("--scale-reg", type=float, default=0.0)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_qlog = QlogStream(args.train_qlog)
    val_qlog = QlogStream(args.val_qlog)
    train_hidden = load_hidden_rows(args.train_qcap, train_qlog.n_rows)
    val_hidden = load_hidden_rows(args.val_qcap, val_qlog.n_rows)
    train_input, train_target = train_qlog.targets()
    val_input, val_target = val_qlog.targets()

    weight, weight_meta = load_output_weight(args.model)
    counts = np.bincount(train_target, minlength=weight.shape[0])
    if args.random_partition_control:
        high_rows = np.random.choice(weight.shape[0], size=args.high_rows, replace=False)
        partition_mode = "random_control"
    else:
        high_rows = np.argsort(-counts, kind="stable")[:args.high_rows]
        partition_mode = "train_target_frequency"

    t0 = time.time()
    head = TieredHead(weight, high_rows, args.bits, args.block, device)
    del weight

    result = {
        "schema": "qwen4boom.output-head-tiered-qat.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "BOUNDED_PYTORCH_SCREEN_NOT_RUNTIME_IMPLEMENTATION",
        "config": vars(args),
        "partition_mode": partition_mode,
        "model": {"path": args.model, "sha256": sha256_path(args.model), "output_weight": weight_meta},
        "data": {
            "train": {"rows": int(train_hidden.shape[0]), "qcap_sha256": sha256_path(args.train_qcap), "qlog_sha256": sha256_path(args.train_qlog)},
            "validation": {"rows": int(val_hidden.shape[0]), "qcap_sha256": sha256_path(args.val_qcap), "qlog_sha256": sha256_path(args.val_qlog)},
            "teacher_note": "teacher is the production fallback distribution captured as compressed logits on the same hidden-state generating runtime; this is not BF16-base noninferiority evidence",
        },
        "compression": {
            "baseline_output_stored_bytes": int(weight_meta["stored_bytes"]),
            "baseline_output_bytes_per_row": float(weight_meta["stored_bytes"] / weight_meta["shape"][1]),
            "simulated_tiered_bytes_fp16_scales": head.bytes_fp16_scales,
            "simulated_tiered_bytes_fp32_scales": head.bytes_fp32_scales,
            "compression_ratio_fp16_scales": float(weight_meta["stored_bytes"] / head.bytes_fp16_scales),
            "note": "logical packed bytes for symmetric integer codes plus scales; not an implemented GGUF layout",
        },
        "frequency": {
            "nonzero_train_target_rows": int(np.count_nonzero(counts)),
            "train_target_mass_in_high_rows": float(counts[high_rows].sum() / max(1, counts.sum())),
            "validation_target_mass_in_high_rows": float(np.isin(val_target, high_rows).mean()),
        },
        "setup_seconds": time.time() - t0,
    }

    eval_t0 = time.time()
    result["initial_validation"] = {
        "exact_reconstruction_control": evaluate(head, val_qlog, val_hidden, val_target, device, "exact", teacher_mode=args.teacher_mode),
        "zero_tail_negative_control": evaluate(head, val_qlog, val_hidden, val_target, device, "zero_tail", teacher_mode=args.teacher_mode),
        "ptq_before_training": evaluate(head, val_qlog, val_hidden, val_target, device, "ptq", teacher_mode=args.teacher_mode),
    }
    result["initial_train_ptq"] = evaluate(head, train_qlog, train_hidden, train_target, device, "ptq", batch_size=64, teacher_mode=args.teacher_mode)
    result["initial_eval_seconds"] = time.time() - eval_t0

    init_log_scale = head.log_scale.detach().clone()
    params = [head.log_scale, head.log_row_scale]
    opt = torch.optim.Adam(params, lr=args.lr)
    n = train_hidden.shape[0]
    batch = args.batch_size
    steps_per_epoch = int(np.ceil(n / batch))
    total_steps = int(np.ceil(steps_per_epoch * args.epochs))
    hidden_gpu = torch.from_numpy(train_hidden).to(device)
    train_target_gpu = torch.from_numpy(train_target).to(device)
    step = 0
    best = {"val_kld": float("inf")}
    history = []
    train_t0 = time.time()
    while step < total_steps:
        order = np.random.permutation(n)
        for start in range(0, n, batch):
            if step >= total_steps:
                break
            idx_np = order[start:start + batch]
            idx_gpu = torch.from_numpy(idx_np).to(device)
            h = hidden_gpu[idx_gpu].float()
            lp_t = teacher_logprobs(head, train_qlog, idx_np, h, head.perm, device, args.teacher_mode).float()
            pt = torch.exp(lp_t)
            logits = head.logits(h)
            loss = (torch.logsumexp(logits, dim=-1) - (pt * logits).sum(dim=1)).mean()
            if args.scale_reg:
                loss = loss + args.scale_reg * ((head.log_scale - init_log_scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0 or step == total_steps:
                history.append({"step": step, "loss": float(loss.detach().cpu())})
        val = evaluate(head, val_qlog, val_hidden, val_target, device, "trained", batch_size=64, teacher_mode=args.teacher_mode)
        val["completed_steps"] = step
        history.append({"validation_after_epoch": val})
        if val["kld_mean"] < best["val_kld"]:
            best = {"val_kld": val["kld_mean"], "step": step,
                    "log_scale": head.log_scale.detach().cpu().numpy().copy(),
                    "log_row_scale": head.log_row_scale.detach().cpu().numpy().copy()}
    result["training"] = {
        "steps": step,
        "seconds": time.time() - train_t0,
        "history_tail": history[-12:],
        "best_validation": {"kld_mean": best["val_kld"], "step": best["step"]},
    }
    if "log_scale" in best:
        with torch.no_grad():
            head.log_scale.copy_(torch.from_numpy(best["log_scale"]).to(device))
            head.log_row_scale.copy_(torch.from_numpy(best["log_row_scale"]).to(device))
        np.savez_compressed(os.path.join(args.out_dir, "trained_scales.npz"),
                            log_scale=best["log_scale"], log_row_scale=best["log_row_scale"],
                            perm=head.perm_np, high_rows=high_rows)

    result["final"] = {
        "train_trained_best_checkpoint": evaluate(head, train_qlog, train_hidden, train_target, device, "trained", batch_size=64, teacher_mode=args.teacher_mode),
        "validation_trained_best_checkpoint": evaluate(head, val_qlog, val_hidden, val_target, device, "trained", batch_size=64, teacher_mode=args.teacher_mode),
    }
    result["independent_qlog_crosscheck"] = {
        "exact_reconstruction": evaluate(head, val_qlog, val_hidden, val_target, device, "exact", batch_size=64, teacher_mode="qlog"),
        "trained_best_checkpoint": evaluate(head, val_qlog, val_hidden, val_target, device, "trained", batch_size=64, teacher_mode="qlog"),
        "note": "qlog is uint16/clipped runtime-captured logprob evidence; exact-head teacher is the internally consistent downstream distillation target",
    }
    result["total_seconds"] = time.time() - t0
    out = os.path.join(args.out_dir, "OUTPUT_HEAD_TIERED_QAT.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({"out": out, "final_val": result["final"]["validation_trained_best_checkpoint"], "initial_val": result["initial_validation"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
