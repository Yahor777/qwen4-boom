"""Train Qwen4's final MoE block from cached student activations on a T4."""
import argparse
import json
import math
import os
import random
import shutil

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prune_gguf import ROOT, OUT, WEIGHTS


def gpu(array):
    return torch.from_numpy(np.asarray(array).copy()).to("cuda")


def data(domain, index):
    with np.load(ROOT / "A" / f"teacher-{domain}-{index}.npz") as teacher, \
            np.load(ROOT / "A" / f"student-{domain}-{index}.npz") as student:
        np.testing.assert_array_equal(student["ids"], teacher["ids"])
        return (gpu(student["hidden"]), gpu(student["gated"]), gpu(student["head"]),
                gpu(teacher["top"]).long(), gpu(teacher["values"]).log_softmax(-1))


class Tail(nn.Module):
    def __init__(self, reader, rank):
        super().__init__()
        self.weights = {}
        for tensor in reader.tensors:
            name = tensor.name.removeprefix("blk.39.").removesuffix(".weight")
            if not name.startswith(("output", "ffn_", "hc_", "attn_output")):
                continue
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
                value = gpu(tensor.data)
            else:
                value = gpu(gguf.dequantize(tensor.data, tensor.tensor_type)).half()
            self.weights[name] = value
        self.tuned = nn.ParameterDict({k: nn.Parameter(self.weights[k].clone()) for k in
                                      ("ffn_gate_inp", "hc_ffn_norm", "output_hc_norm")})
        self.left = nn.ParameterDict()
        self.right = nn.ParameterDict()
        for key in ("attn_output", "ffn_down_exps"):
            *batch, rows, width = self.weights[key].shape
            self.left[key] = nn.Parameter(torch.zeros(*batch, rows, rank, device="cuda"))
            self.right[key] = nn.Parameter(torch.randn(*batch, rank, width, device="cuda") / math.sqrt(width))

    def matrix(self, name):
        if name in self.tuned:
            return self.tuned[name]
        base = self.weights[name]
        if name in self.left:
            return base.float() + self.left[name] @ self.right[name]
        return base

    def mix(self, residual, prefix):
        # b13368 build_hc_mix uses a separate RMS for each of four residual streams.
        x = F.rms_norm(residual, (2048,), eps=1e-6).flatten(1) * self.matrix(prefix + "_norm")
        suffix = "_down" if prefix == "output_hc" else "_down_inject"
        lo = F.linear(x, self.weights[prefix + suffix].float()) / 4
        gate = F.linear(F.silu(lo[:, :256]), self.weights[prefix + "_up"].float())
        mixed = (x * gate.sigmoid()).view_as(residual).mean(1)
        return mixed, 2 * lo[:, 256:].sigmoid().unsqueeze(-1)

    def ffn(self, x, routes=None):
        def linear(kind):
            return F.linear(x, self.weights["ffn_" + kind + "_shexp"].float())

        shared = F.linear(F.silu(linear("gate")) * linear("up"), self.matrix("ffn_down_shexp").float())
        shared = shared * linear("gate_inp").sigmoid().view(-1, 1)
        all_logits = F.linear(x, self.tuned["ffn_gate_inp"])
        if routes is None:
            logits, ids = all_logits.topk(8)
        else:
            ids = routes
            logits = all_logits.gather(1, ids)
        # Dense batched products avoid materializing a separate weight copy per token.
        weights = torch.zeros(len(x), len(self.weights["ffn_down_exps"]), device=x.device)
        weights = weights.scatter(1, ids, logits.softmax(-1)).T.unsqueeze(-1)
        gate = x.half() @ self.weights["ffn_gate_exps"].mT
        up = x.half() @ self.weights["ffn_up_exps"].mT
        activations = F.silu(gate.float()) * up.float() * weights
        routed = activations.half() @ self.matrix("ffn_down_exps").half().mT
        return shared + routed.sum(0, dtype=torch.float32)

    def forward(self, hidden, gated):
        _, inject = self.mix(hidden, "hc_attn")
        residual = hidden + inject * F.linear(gated, self.matrix("attn_output")).unsqueeze(1)
        x, inject = self.mix(residual, "hc_ffn")
        head, _ = self.mix(residual + inject * self.ffn(x).unsqueeze(1), "output_hc")
        return head

    def loss(self, batch):
        hidden, gated, _, indices, log_teacher = batch
        head = self(hidden, gated)
        # Normalize the student over the entire vocabulary. Teacher mass is truncated to top 64.
        logits = F.linear(head.half(), self.weights["output"]).float()
        log_student = logits.log_softmax(-1).gather(1, indices)
        return F.kl_div(log_student, log_teacher, log_target=True, reduction="batchmean")

    @torch.no_grad()
    def merge(self, reader, source, target):
        tmp = target.with_suffix(".partial")
        shutil.copyfile(source, tmp)
        with tmp.open("r+b") as stream:
            for tensor in reader.tensors:
                key = tensor.name.removeprefix("blk.39.").removesuffix(".weight")
                if key not in self.tuned and key not in self.left:
                    continue
                values = self.matrix(key).float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(key)
                raw = gguf.quantize(values, tensor.tensor_type)
                if raw.nbytes != tensor.n_bytes:
                    raise ValueError(key)
                stream.seek(tensor.data_offset)
                stream.write(raw.tobytes())
        ple = source.with_name(source.name.replace("00001-of", "00002-of"))
        link = target.with_name(target.name.replace("00001-of", "00002-of"))
        if not link.exists():
            os.link(ple, link)
        if not link.samefile(ple):
            raise ValueError("Wrong PLE")
        tmp.replace(target)


def train(epochs, rank):
    torch.manual_seed(42)
    rng = random.Random(42)
    source = OUT / "reap64-Q8_0-00001-of-00002.gguf"
    reader = gguf.GGUFReader(str(source))
    model = Tail(reader, rank)
    train_set = [data(domain, i) for i in range(3) for domain in WEIGHTS]
    validation = {domain: data(domain, 3) for domain in WEIGHTS}
    with torch.no_grad():
        hidden, gated, head, *_ = train_set[0]
        cosine = F.cosine_similarity(model(hidden, gated), head).mean().item()
        print("llama.cpp head cosine", cosine, flush=True)
        if not cosine > 0.98:
            raise ValueError("Check the frozen block reconstruction")
    optimizer = torch.optim.AdamW([dict(params=model.tuned.parameters(), lr=0.0001),
                                   dict(params=model.left.parameters(), lr=0.001),
                                   dict(params=model.right.parameters(), lr=0.001)], weight_decay=0)
    report = dict(rank=rank, seed=42, cosine=cosine, epochs=[])
    best = math.inf
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            rng.shuffle(train_set)
            for batch in train_set:
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        with torch.no_grad():
            valid = {domain: model.loss(batch).item() for domain, batch in validation.items()}
            mean = sum(valid.values()) / len(valid)
            if not math.isfinite(mean):
                raise ValueError("Nonfinite validation KL")
            if mean < best:
                best = mean
                state = {k: v.clone() for k, v in model.state_dict().items()}
                report["best_epoch"] = epoch
            row = dict(epoch=epoch, train=losses, valid=valid, mean=mean)
            print(row, flush=True)
            report["epochs"].append(row)
    report["peak_allocated"] = torch.cuda.max_memory_allocated()
    (OUT / "distill.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["best_epoch"]:
        model.load_state_dict(state)
        model.merge(reader, source, OUT / "kd64-Q8_0-00001-of-00002.gguf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    train(args.epochs, args.rank)
