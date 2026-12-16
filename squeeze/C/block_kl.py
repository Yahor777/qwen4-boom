"""End-to-end top-64 forward KL via block checkpointing and CPU weight offload."""
import argparse
import json
import math
import os
import shutil
import time

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from block_fit import DOMAIN_WEIGHTS, RUN, SEED, average, load_samples, save, snapshot
from qwen_block import BASE, OUT, Block, Tail, gpu, unpack

TARGET = OUT / "kd96-Q8_0-00001-of-00002.gguf"


def restore(tensors, layer, state=None):
    if state is None:
        checkpoint = torch.load(RUN / f"block-{layer:02}.pt", weights_only=True)
        state = checkpoint["params"]
    block = Block(tensors, layer, adapt_up="left.ffn_up_exps" in state)
    block.load_state_dict(state, strict=True)
    return block


def offload(block):
    block.weights = {name: value.cpu() for name, value in block.weights.items()}


def stage(block):
    # Leave the frozen copy in host memory. Only adapter parameters live on GPU.
    if hasattr(block, "stage_weights"):
        return block.stage_weights()
    return {name: value.cuda() for name, value in block.weights.items()}


def samples(rows):
    batch = []
    for domain, path in rows:
        with np.load(path) as data:
            batch.append((domain, gpu(data["h0"]).float(), gpu(data["ple"]),
                          gpu(data["top"]).long(), gpu(data["values"]).float().log_softmax(-1)))
    return batch


class Head(Tail):
    def __init__(self, tensors):
        torch.nn.Module.__init__(self)
        self.weights = {k.removesuffix(".weight"): unpack(v) for k, v in tensors.items()
                        if k.startswith("output")}

    def matrix(self, name):
        return self.weights[name]


def logits_loss(head, hidden, ids, teacher):
    mixed, _ = head.mix(hidden, "output_hc")
    logits = F.linear(mixed.half(), head.weights["output"]).float()
    selected = logits.log_softmax(-1).gather(1, ids)
    return F.kl_div(selected, teacher, log_target=True, reduction="batchmean")


def sweep(blocks, head, rows, train=False):
    batch = samples(rows)
    checkpoints = []
    states = [row[1] for row in batch]
    with torch.no_grad():
        for block in blocks:
            if train:
                checkpoints.append([x.cpu() for x in states])
            host = block.weights
            block.weights = stage(block)
            states = [block(x, row[2]) for x, row in zip(states, batch, strict=True)]
            block.weights = host

    derivatives = []
    scores = {domain: [] for domain in DOMAIN_WEIGHTS}
    total_weight = sum(DOMAIN_WEIGHTS[row[0]] for row in batch)
    with torch.set_grad_enabled(train):
        for x, (domain, _, _, ids, teacher) in zip(states, batch, strict=True):
            x.requires_grad_(train)
            loss = logits_loss(head, x, ids, teacher)
            scores[domain].append(loss.item())
            if train:
                weighted = loss * (128 * DOMAIN_WEIGHTS[domain] / total_weight)
                derivatives.append(torch.autograd.grad(weighted, x)[0])
    if train:
        # Recompute each entire block under autograd, including both mixers,
        # PLE, attention/DeltaNet and both FFN paths, on the student's inputs.
        for block in reversed(blocks):
            host = block.weights
            block.weights = stage(block)
            for i, x in enumerate(checkpoints.pop()):
                x = x.cuda().requires_grad_()
                block(x, batch[i][2]).backward(derivatives[i])
                derivatives[i] = x.grad
            block.weights = host
    result = {domain: float(np.mean(values)) for domain, values in scores.items() if values}
    if not math.isfinite(average(result)):
        raise ValueError(result)
    return result


def train(steps):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    data = load_samples()
    tensors = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    blocks = []
    for layer in range(40):
        block = restore(tensors, layer)
        offload(block)
        blocks.append(block)
    head = Head(tensors)
    parameters = [p for block in blocks for p in block.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0)
    history = [sweep(blocks, head, data["valid"])]
    print("valid", 0, average(history[0]), history[0], flush=True)
    best = 0
    norms = []
    for step in range(steps):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        rows = data["train"][step * 7:(step + 1) * 7]
        training = sweep(blocks, head, rows, train=True)
        layer_norms = [torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0, error_if_nonfinite=True).item()
                       for block in blocks]
        if min(layer_norms) <= 0:
            raise ValueError("Disconnected layer")
        norms.append(layer_norms)
        optimizer.step()
        history.append(sweep(blocks, head, data["valid"]))
        print("step", step + 1, average(training), average(history[-1]), time.monotonic() - start, flush=True)
        if average(history[-1]) < average(history[best]):
            best = step + 1
            save([snapshot(block) for block in blocks], RUN / "best.pt")
    save([snapshot(block) for block in blocks], RUN / "last.pt")
    report = dict(valid=history, best_step=best, gradients=norms,
                  peak_torch_bytes=torch.cuda.max_memory_allocated())
    (RUN / "kl.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def merge(states=None, target=TARGET):
    if states is None:
        report = json.loads((RUN / "kl.json").read_bytes())
        states = (torch.load(RUN / "best.pt", weights_only=True)
                  if report["best_step"] else [None] * 40)
    if len(states) != 40:
        raise ValueError("Incomplete adapter checkpoint")
    tensors = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    tmp = target.with_suffix(".partial")
    shutil.copyfile(BASE, tmp)
    with tmp.open("r+b") as stream:
        for i, state in enumerate(states):
            block = restore(tensors, i, state)
            for key in [*block.tuned, *block.left]:
                tensor = tensors[f"blk.{i}.{key}.weight"]
                values = block.matrix(key).float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(tensor.name)
                raw = gguf.quantize(values, tensor.tensor_type)
                if raw.nbytes != tensor.n_bytes:
                    raise ValueError(tensor.name)
                stream.seek(tensor.data_offset)
                stream.write(raw.tobytes())
            print("merged", i, flush=True)
            del block
    ple = BASE.with_name(BASE.name.replace("00001-of", "00002-of"))
    link = target.with_name(target.name.replace("00001-of", "00002-of"))
    if not link.exists():
        os.link(ple, link)
    if not link.samefile(ple):
        raise ValueError("Wrong PLE")
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if not args.merge_only:
        train(args.steps)
    merge()
