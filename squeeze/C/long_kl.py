"""Continue KD96 from the four-step checkpoint with a growing CPU teacher pool."""
import argparse
import json
import math
import random
import time

import gguf
import numpy as np
import torch

from block_fit import DOMAIN_WEIGHTS, RUN, SEED, average, load_samples, save, snapshot
from block_kl import Head, merge, sweep
from qwen_block import BASE, DATA, OUT, Block, decode_q8

STREAM = DATA.parent / "stream96"
DEST = OUT / "long96"
MODEL = OUT / "long96-Q8_0-00001-of-00002.gguf"
DOMAINS = list(DOMAIN_WEIGHTS)
PERIOD = [domain for domain, count in DOMAIN_WEIGHTS.items() for _ in range(count)]


class StreamBlock(Block):
    """Keep expert banks in their original Q8 format until a block is evaluated."""
    def __init__(self, tensors, i, params, resident):
        super().__init__(tensors, i, adapt_up=True)
        missing, extra = self.load_state_dict(params, strict=False)
        if set(missing) != {"left.ffn_up_exps", "right.ffn_up_exps"} or extra:
            raise ValueError((missing, extra))
        self.banks = {}
        for name in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            del self.weights[name]
            tensor = tensors[f"blk.{i}.{name}.weight"]
            if tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0:
                raise ValueError(tensor.name)
            packed = torch.from_numpy(tensor.data.copy())
            self.banks[name] = packed.cuda() if i < resident else packed.pin_memory()

    def stage_weights(self):
        weights = self.weights.copy()
        for name, packed in self.banks.items():
            weights[name] = decode_q8(packed.cuda(non_blocking=True))
        return weights


def choose(step, used):
    # Every 11 steps give the four priority domains twice the sample count.
    cycle, offset = divmod(step - 1, len(PERIOD))
    order = PERIOD.copy()
    random.Random(SEED + cycle).shuffle(order)
    domain = order[offset]
    paths = sorted(STREAM.glob(f"{domain}-[0-9][0-9][0-9].npz"))
    paths.extend(DATA / f"{domain}-{i:02}.npz" for i in range(16))
    least = min(used.get(p.name, 0) for p in paths)
    pool = [p for p in paths if used.get(p.name, 0) == least]
    path = random.Random(SEED + step).choice(pool)
    used[path.name] = least + 1
    return domain, path


def rate(step, steps, peak, warmup):
    if step <= warmup:
        return peak * step / warmup
    phase = (step - warmup) / (steps - warmup)
    return peak * (0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2)


def train(args):
    DEST.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    valid = load_samples()["valid"]
    tensors = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    initial = torch.load(RUN / "best.pt", weights_only=True)
    blocks = [StreamBlock(tensors, i, params, args.resident) for i, params in enumerate(initial)]
    del initial
    head = Head(tensors)
    params = [p for block in blocks for p in block.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    resume = DEST / "resume.pt"
    best_path = DEST / "best.pt"
    settings = dict(steps=args.steps, lr=args.lr, warmup=args.warmup)
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Schedule differs from saved checkpoint")
        for block, saved in zip(blocks, state["params"], strict=True):
            block.load_state_dict(saved)
        optimizer.load_state_dict(state["optimizer"])
        report = state["report"]
        del state
    else:
        result = sweep(blocks, head, valid)
        report = dict(best=0, used={}, validation=[dict(step=0, mean=average(result), scores=result)],
                      settings=settings, losses=[])
        save([snapshot(b) for b in blocks], best_path)
    best = min(row["mean"] for row in report["validation"])
    print("start", len(report["losses"]), "best", best, "parameters", sum(p.numel() for p in params), flush=True)
    for step in range(len(report["losses"]) + 1, args.steps + 1):
        start = time.monotonic()
        domain, path = choose(step, report["used"])
        lr = rate(step, args.steps, args.lr, args.warmup)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = sweep(blocks, head, [(domain, path)], train=True)[domain]
        for p in params:
            p.grad.div_(128)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        report["losses"].append(dict(step=step, window=path.name, kl=loss, lr=lr, norm=norm))
        if step <= 5 or step % 10 == 0:
            print(step, domain, loss, lr, norm, time.monotonic() - start,
                  torch.cuda.max_memory_allocated(), flush=True)
        if step % 100 and step != args.steps:
            continue
        optimizer.zero_grad(set_to_none=True)
        result = sweep(blocks, head, valid)
        score = average(result)
        report["validation"].append(dict(step=step, mean=score, scores=result))
        values = [snapshot(b) for b in blocks]
        if score < best:
            report["best"] = step
            best = score
            save(values, best_path)
        report["peak_torch_bytes"] = torch.cuda.max_memory_allocated()
        save(dict(settings=settings, optimizer=optimizer.state_dict(), params=values, report=report), resume)
        tmp = DEST / "history.tmp"
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        tmp.replace(DEST / "history.json")
        print("valid", step, score, "best", report["best"], "unique", len(report["used"]), flush=True)
        del values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--resident", type=int, default=3)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(torch.load(DEST / "best.pt", weights_only=True), MODEL)
    else:
        train(args)
