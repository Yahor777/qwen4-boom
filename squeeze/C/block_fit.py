"""Fit the 40 unquantized-adapter blocks to original Q8_0 hidden states."""
import argparse
import hashlib
import json
import random
import time

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from prune_gguf import WEIGHTS
from qwen_block import BASE, DATA, OUT, Block, gpu

DOMAIN_WEIGHTS = {**WEIGHTS, "chat": 2, "long": 1}
RUN = OUT / "kd96"
SEED = 42


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def snapshot(model):
    return {key: value.detach().cpu() for key, value in model.named_parameters()}


def load_samples():
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    samples = {"train": [], "valid": []}
    for entry in manifest["records"]:
        domain = entry["domain"]
        path = DATA / (entry["name"] + ".npz")
        with np.load(path) as data:
            if hashlib.sha256(data["ids"].tobytes()).hexdigest() != entry["sha256"]:
                raise ValueError(path)
        samples[entry["split"]].append((domain, path))
    for split, rows in samples.items():
        hashes = [e["sha256"] for e in manifest["records"] if e["split"] == split]
        if len(set(hashes)) != len(rows):
            raise ValueError(f"Duplicate sequence in {split}")
        for i in range(0, len(rows), 7):
            if [d for d, _ in rows[i:i+7]] != list(DOMAIN_WEIGHTS):
                raise ValueError("Unbalanced domains")
    train = {e["sha256"] for e in manifest["records"] if e["split"] == "train"}
    if any(e["sha256"] in train for e in manifest["records"] if e["split"] == "valid"):
        raise ValueError("Validation leakage")
    return samples


def pairs(rows, layer):
    for domain, path in rows:
        with np.load(path) as data:
            x = torch.from_numpy(data[f"h{layer}"])
            y = torch.from_numpy(data[f"h{layer+1}"])
            ple = torch.from_numpy(data["ple"]) if layer == 1 else None
            yield domain, x, y, ple


def mse(model, row):
    _, x, target, ple = row
    pred = model(x.cuda().float(), ple.cuda() if ple is not None else None)
    return F.mse_loss(pred, target.cuda().float())


def average(values):
    return float(np.average(list(values.values()), weights=[DOMAIN_WEIGHTS[k] for k in values]))


@torch.no_grad()
def evaluate(model, rows):
    scores = {domain: [] for domain in DOMAIN_WEIGHTS}
    for row in rows:
        scores[row[0]].append(mse(model, row).item())
    result = {domain: float(np.mean(values)) for domain, values in scores.items()}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Invalid validation error")
    return result


def fit(model, train, valid, epochs):
    optimizer = torch.optim.AdamW([
        {"params": model.tuned.parameters(), "lr": 0.00025},
        {"params": model.left.parameters(), "lr": 0.001},
        {"params": model.right.parameters(), "lr": 0.001},
    ], weight_decay=0)
    history = [evaluate(model, valid)]
    best = snapshot(model)
    best_epoch = 0
    # A constant scale per layer keeps gradients flowing through fp16 GEMMs.
    scale = 32 / np.mean([mse(model, row).detach().item() for row in train[:7]])
    rng = random.Random(SEED + model.layer)
    by_domain = [[row for row in train if row[0] == d] for d in DOMAIN_WEIGHTS]
    for epoch in range(1, epochs + 1):
        for domain_rows in by_domain:
            rng.shuffle(domain_rows)
        for batch in zip(*by_domain, strict=True):
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                weight = DOMAIN_WEIGHTS[row[0]] / sum(DOMAIN_WEIGHTS.values())
                (mse(model, row) * (scale * weight)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
        history.append(evaluate(model, valid))
        if average(history[-1]) < average(history[best_epoch]):
            best_epoch = epoch
            best = snapshot(model)
        print(model.layer, epoch, average(history[-1]) / average(history[0]), best_epoch, flush=True)
    return dict(layer=model.layer, history=history, best_epoch=best_epoch), best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tensors = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    if args.pilot:
        samples = {split: [(d, DATA / f"{d}-{i:02}.npz") for d in DOMAIN_WEIGHTS]
                   for split, i in (("train", 0), ("valid", 1))}
    else:
        samples = load_samples()
        RUN.mkdir(exist_ok=True)
    report = []
    for i in ([0, 1, 3, 20, 39] if args.pilot else range(40)):
        start = time.monotonic()
        path = RUN / f"block-{i:02}.pt"
        if not args.pilot and path.exists():
            state = torch.load(path, weights_only=True)
            if state["report"]["layer"] != i or state["epochs"] != args.epochs:
                raise ValueError("Incompatible block checkpoint")
            report.append(state["report"])
            continue
        torch.manual_seed(SEED + i)
        model = Block(tensors, i)
        row, params = fit(model, list(pairs(samples["train"], i)), list(pairs(samples["valid"], i)), args.epochs)
        row["seconds"] = time.monotonic() - start
        row["peak_torch_bytes"] = torch.cuda.max_memory_allocated()
        report.append(row)
        if not args.pilot:
            save(dict(report=row, params=params, epochs=args.epochs), path)
        print("finished", i, row["seconds"], row["peak_torch_bytes"], flush=True)
        del model
    if not args.pilot:
        (RUN / "mse.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
