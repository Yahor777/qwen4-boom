#!/usr/bin/env python3
"""Bounded train/validation test of compositional learned n-gram memory representations.

All fitting uses calibration sequences only. Validation is diagnostic evaluation, not
hyperparameter selection. Numeric bucket ids are never supplied as model inputs.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from phase13_common import HEADS, OUT, WIDTH, json_dump, load_all, write_csv
from ngram_trace_analysis import PLE_EOS_TOKEN_ID, PLE_HEAD_OFFSETS, ple_rows_for_tokens
from run_cp_pareto import exact_forward_cache
from phase11_common import compare_forward
from phase9_common import decomposed_ple_forward


@dataclass
class Samples:
    contexts: np.ndarray
    heads: np.ndarray
    target: np.ndarray
    rows: np.ndarray
    mixed: np.ndarray
    seq_indices: np.ndarray
    positions: np.ndarray
    domains: list[str]


def contexts_for_tokens(tokens: np.ndarray) -> np.ndarray:
    out = np.zeros((len(tokens), 3), dtype=np.int64)
    for i, tok in enumerate(tokens):
        ctx = [int(tok), PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID]
        cut = False
        for s in (1, 2):
            pos = i - s
            pred = int(tokens[pos]) if pos >= 0 else -1
            cut = cut or pred < 0 or pred == PLE_EOS_TOKEN_ID
            ctx[s] = PLE_EOS_TOKEN_ID if cut else pred
        out[i] = ctx
    return out


def collect_samples(seqs: list[dict], split: str) -> Samples:
    contexts = []
    heads = []
    target = []
    rowids = []
    mixed = []
    seq_indices = []
    positions = []
    domains = []
    for s in seqs:
        if s["split"] != split:
            continue
        calc_rows, mix = ple_rows_for_tokens([int(x) for x in s["tokens"]])
        if not np.array_equal(calc_rows, s["rows"]):
            raise AssertionError("hash lookup mismatch")
        ctx = contexts_for_tokens(s["tokens"])
        emb = s["embedding"].reshape(len(s["tokens"]), HEADS, WIDTH)
        for t in range(len(s["tokens"])):
            ngram_len = np.array([2] * 8 + [3] * 8, dtype=np.int64)
            contexts.append(np.repeat(ctx[t:t + 1], HEADS, axis=0))
            heads.append(np.arange(HEADS, dtype=np.int64))
            target.append(emb[t])
            rowids.append(s["rows"][t])
            mixed.append(np.repeat(mix[t, 0], 8).astype(np.uint64).tolist() + np.repeat(mix[t, 1], 8).astype(np.uint64).tolist())
            seq_indices.extend([s["index"]] * HEADS)
            positions.extend([t] * HEADS)
            domains.extend([s["domain"]] * HEADS)
    return Samples(
        contexts=np.concatenate(contexts, axis=0),
        heads=np.concatenate(heads, axis=0),
        target=np.concatenate(target, axis=0).astype(np.float32),
        rows=np.concatenate(rowids, axis=0).astype(np.int64),
        mixed=np.array(mixed, dtype=np.uint64).reshape(-1),
        seq_indices=np.array(seq_indices, dtype=np.int64),
        positions=np.array(positions, dtype=np.int64),
        domains=domains,
    )


def row_rel(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred.astype(np.float64) - target.astype(np.float64), axis=1) / (np.linalg.norm(target.astype(np.float64), axis=1) + 1e-12)


class HashCompMLP(torch.nn.Module):
    def __init__(self, buckets: int, hash_dim: int, hidden: int):
        super().__init__()
        self.buckets = buckets
        self.hash_dim = hash_dim
        self.emb1 = torch.nn.Embedding(buckets, hash_dim)
        self.emb2 = torch.nn.Embedding(buckets, hash_dim)
        self.head = torch.nn.Embedding(HEADS, 8)
        in_dim = 3 * 2 * hash_dim + 8
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, WIDTH),
        )
        with torch.no_grad():
            self.emb1.weight.normal_(0.0, 0.02)
            self.emb2.weight.normal_(0.0, 0.02)
            self.head.weight.zero_()

    def token_features(self, tok: torch.Tensor, salt: int) -> torch.Tensor:
        x = tok.to(torch.int64) + np.int64(1000003 * salt)
        h1 = (x * np.int64(1000003) + np.int64(1299709)) % self.buckets
        h2 = ((x ^ np.int64(0x9E3779B9)) * np.int64(10807) + np.int64(101)) % self.buckets
        return torch.cat([self.emb1(h1), self.emb2(h2)], dim=-1)

    def forward(self, ctx: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
        feats = [self.token_features(ctx[:, i], i + 1) for i in range(3)]
        x = torch.cat(feats + [self.head(head)], dim=-1)
        return self.net(x)


class TokenCompMLP(torch.nn.Module):
    def __init__(self, vocab: int, dim: int, hidden: int):
        super().__init__()
        self.tok = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Embedding(HEADS, 8)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3 * dim + 8, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, WIDTH),
        )
        with torch.no_grad():
            self.tok.weight.zero_()
            self.head.weight.zero_()

    def forward(self, ctx: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.tok(ctx[:, 0]), self.tok(ctx[:, 1]), self.tok(ctx[:, 2]), self.head(head)], dim=-1)
        return self.net(x)


def parameter_bytes(model: torch.nn.Module, dtype_bytes: int = 4) -> int:
    return sum(p.numel() for p in model.parameters()) * dtype_bytes + sum(b.numel() for b in model.buffers()) * dtype_bytes


def train_model(model: torch.nn.Module, train: Samples, epochs: int, lr: float, seed: int) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    model = model.float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ctx = torch.from_numpy(train.contexts.astype(np.int64))
    hd = torch.from_numpy(train.heads.astype(np.int64))
    y = torch.from_numpy(train.target.astype(np.float32))
    n = len(y)
    batch = 256
    t0 = time.perf_counter()
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for st in range(0, n, batch):
            ix = perm[st:st + batch]
            pred = model(ctx[ix], hd[ix])
            loss = torch.mean((pred - y[ix]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(ix)
        losses.append(tot / n)
    return model.eval(), {"train_wall_time_s": time.perf_counter() - t0, "train_mse_first": losses[0], "train_mse_last": losses[-1], "epochs": epochs, "lr": lr}


def predict_model(model: torch.nn.Module, samples: Samples) -> np.ndarray:
    with torch.no_grad():
        ctx = torch.from_numpy(samples.contexts.astype(np.int64))
        hd = torch.from_numpy(samples.heads.astype(np.int64))
        return torch.cat([model(ctx[i:i + 4096], hd[i:i + 4096]) for i in range(0, len(ctx), 4096)], dim=0).numpy().astype(np.float32)


def mean_head_model(train: Samples) -> np.ndarray:
    out = np.zeros((HEADS, WIDTH), dtype=np.float32)
    for h in range(HEADS):
        out[h] = train.target[train.heads == h].mean(axis=0)
    return out


def exact_memory_model(train: Samples, val: Samples, fallback: np.ndarray) -> tuple[np.ndarray, dict]:
    """Exact row/bucket memory plus mean fallback.

    Keys are canonical global PLE row ids (head-specific buckets), not full ngrams.
    This preserves original collision semantics: all ngrams mapping to one bucket share
    exactly the same stored vector. A new ngram in a previously seen bucket is a hit;
    only a previously unseen bucket is a miss.
    """
    memory = {}
    for row_id, target in zip(train.rows, train.target):
        memory[int(row_id)] = target
    pred = np.empty_like(val.target)
    hit = np.zeros(len(val.rows), dtype=bool)
    for i, row_id in enumerate(val.rows):
        key = int(row_id)
        if key in memory:
            pred[i] = memory[key]
            hit[i] = True
        else:
            pred[i] = fallback[val.heads[i]]
    return pred, {"entries": len(memory), "stored_bf16_bytes": len(memory) * WIDTH * 2, "hit_fraction_validation_accesses": float(hit.mean()), "hit_mask": hit}


def apply_exact_seen_row_override(pred: np.ndarray, train: Samples, val: Samples) -> tuple[np.ndarray, int]:
    memory = {}
    for row_id, target in zip(train.rows, train.target):
        memory[int(row_id)] = target
    out = pred.copy()
    hits = 0
    for i, row_id in enumerate(val.rows):
        key = int(row_id)
        if key in memory:
            out[i] = memory[key]
            hits += 1
    return out, hits


def diagnostics(pred: np.ndarray, samples: Samples, train_rows: set[int], train_mixed: set[int]) -> dict:
    rr = row_rel(pred, samples.target)
    unseen_row = np.array([int(r) not in train_rows for r in samples.rows])
    unseen_mixed = np.array([int(m) not in train_mixed for m in samples.mixed])
    return {
        "row_rel_l2_mean": float(rr.mean()),
        "row_rel_l2_p90": float(np.percentile(rr, 90)),
        "seen_row_rel_l2_mean": float(rr[~unseen_row].mean()) if np.any(~unseen_row) else None,
        "unseen_row_rel_l2_mean": float(rr[unseen_row].mean()) if np.any(unseen_row) else None,
        "seen_mixed_rel_l2_mean": float(rr[~unseen_mixed].mean()) if np.any(~unseen_mixed) else None,
        "unseen_mixed_rel_l2_mean": float(rr[unseen_mixed].mean()) if np.any(unseen_mixed) else None,
        "unseen_row_fraction": float(unseen_row.mean()),
        "unseen_mixed_fraction": float(unseen_mixed.mean()),
    }


def evaluate_access_functional(pred: np.ndarray, val: Samples, seqs: list[dict], weights: dict, exact_cache: dict) -> dict:
    """Validate exact PLE operators using direct per-access compositional embeddings.

    This does not convert predictions back into a row table: compositional memory is
    a replacement lookup function keyed by token context and head, so evaluating it
    through exact original rows would be circular.
    """
    sample_index = {}
    for i in range(len(pred)):
        sample_index[(int(val.seq_indices[i]), int(val.positions[i]), int(val.heads[i]))] = i
    vals = []
    domains = {}
    for s in seqs:
        if s["split"] != "validation":
            continue
        emb = np.zeros((len(s["tokens"]), HEADS * WIDTH), dtype=np.float32)
        for t in range(len(s["tokens"])):
            for h in range(HEADS):
                i = sample_index[(s["index"], t, h)]
                emb[t, h * WIDTH:(h + 1) * WIDTH] = pred[i]
        hidden = torch.from_numpy(s["hidden"].astype(np.float32))
        q = decomposed_ple_forward(torch.from_numpy(emb), hidden, weights)
        m = compare_forward(q, exact_cache[s["index"]])
        arr = m["output_rel"]
        vals.extend(arr.tolist())
        domains.setdefault(s["domain"], []).extend(arr.tolist())
    worst_domain, worst_vals = max(domains.items(), key=lambda kv: float(np.mean(kv[1])))
    return {
        "validation_output_mean": float(np.mean(vals)),
        "validation_output_p90": float(np.percentile(vals, 90)),
        "validation_worst_domain": worst_domain,
        "validation_worst_domain_output_mean": float(np.mean(worst_vals)),
    }


def main() -> None:
    torch.set_num_threads(4)
    torch.set_grad_enabled(True)
    rows, seqs, weights, _grams = load_all()
    torch.set_grad_enabled(True)
    train = collect_samples(seqs, "calibration")
    val = collect_samples(seqs, "validation")
    train_rows = set(int(x) for x in train.rows)
    train_mixed = set(int(x) for x in train.mixed)
    records = []
    audit = {"train_samples": len(train.target), "validation_samples": len(val.target), "method": "calibration-only fitting; validation diagnostics only; bucket ids excluded from inputs"}

    means = mean_head_model(train)
    pred_mean = means[val.heads]
    rec = {"candidate": "mean_head_fallback", "storage_bytes": HEADS * WIDTH * 2, "trainable_parameters": HEADS * WIDTH, **diagnostics(pred_mean, val, train_rows, train_mixed), "evidence": "MEASURED bounded validation access-level row reconstruction; not deployable memory quality evidence"}
    records.append(rec)

    exact_pred, exact_info = exact_memory_model(train, val, means)
    rec = {"candidate": "exact_train_ngram_memory_plus_mean_fallback", "storage_bytes": exact_info["stored_bf16_bytes"] + HEADS * WIDTH * 2, "entries": exact_info["entries"], "validation_hit_fraction": exact_info["hit_fraction_validation_accesses"], **diagnostics(exact_pred, val, train_rows, train_mixed), "evidence": "MEASURED bounded validation access-level reconstruction; sparse exact memory has no coverage for unseen ngrams except fallback"}
    records.append(rec)

    models = [
        ("hashcomp16_mlp64", HashCompMLP(1024, 8, 64), 80, 3e-3),
        ("hashcomp32_mlp128", HashCompMLP(4096, 16, 128), 80, 3e-3),
    ]
    max_token = int(max(np.max(train.contexts), np.max(val.contexts))) + 1
    models.append(("tokenembed16_mlp128_upper_bound", TokenCompMLP(max_token, 16, 128), 60, 3e-3))

    trained_preds = {}
    for name, model, epochs, lr in models:
        model, info = train_model(model, train, epochs, lr, seed=20261211)
        pred = predict_model(model, val)
        trained_preds[name] = pred
        params = sum(p.numel() for p in model.parameters())
        rec = {
            "candidate": name,
            "storage_bytes": parameter_bytes(model, 4),
            "trainable_parameters": params,
            **diagnostics(pred, val, train_rows, train_mixed),
            **info,
            "evidence": "MEASURED bounded validation access-level reconstruction after calibration-only training; no validation fitting",
        }
        records.append(rec)
        print(json.dumps({"event": "phase13_compositional_candidate", "candidate": name, "row_rel": rec["row_rel_l2_mean"], "unseen_mixed": rec["unseen_mixed_rel_l2_mean"]}, sort_keys=True))

    exact_entries = len(set(int(x) for x in train.rows))
    for base_name in ("hashcomp32_mlp128", "tokenembed16_mlp128_upper_bound"):
        pred_override, hits = apply_exact_seen_row_override(trained_preds[base_name], train, val)
        base_rec = next(r for r in records if r["candidate"] == base_name)
        rec = {
            "candidate": base_name + "_plus_exact_seen_rows",
            "storage_bytes": int(base_rec["storage_bytes"]) + exact_entries * WIDTH * 2,
            "trainable_parameters": base_rec.get("trainable_parameters"),
            "exact_entries": exact_entries,
            "validation_exact_hit_fraction": hits / len(val.rows),
            **diagnostics(pred_override, val, train_rows, train_mixed),
            "evidence": "MEASURED bounded validation diagnostic; exact memory keyed by canonical row/bucket ids preserves collision semantics for seen buckets; unseen buckets use learned compositional fallback",
        }
        records.append(rec)

    # Bounded functional diagnostic for the strongest small compositional family by
    # training loss-independent fixed choice: hashcomp32. This is not validation model selection.
    exact_cache = exact_forward_cache(seqs, weights)
    fm = evaluate_access_functional(trained_preds["hashcomp32_mlp128"], val, seqs, weights, exact_cache)
    for r in records:
        if r["candidate"] == "hashcomp32_mlp128":
            r.update({f"functional_{k}": v for k, v in fm.items()})
            r["functional_evidence"] = "MEASURED exact-operator validation diagnostic using direct per-access compositional embeddings; downstream KLD/PPL NOT_MEASURED"

    write_csv(OUT / "COMPOSITIONAL_MEMORY_PARETO.csv", records)
    audit["max_token_id_plus_one"] = max_token
    audit["model_count"] = len(models) + 2
    audit["notes"] = "Teacher corpus is only 7 calibration documents x256 positions; this is a falsification screen, not a representative coverage proof. No rows are deleted: missing coverage is explicit fallback."
    json_dump(OUT / "COMPOSITIONAL_MEMORY_AUDIT.json", audit)
    print(json.dumps({"event": "phase13_compositional_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
