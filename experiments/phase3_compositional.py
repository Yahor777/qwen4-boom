#!/usr/bin/env python3
"""Bounded compositional replacement study for PLE rows.

The model inputs are existing token embeddings (already present in the core model),
not the PLE row id.  Calibration and heldout traces remain disjoint.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

import phase3_ple_compression as p3
from ngram_trace_analysis import PLE_EOS_TOKEN_ID, ple_rows_for_tokens
from gguf import GGUFReader
from tokenizers import Tokenizer

CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ZDIM = 32
HIDDEN = 512
SEED = 20261209


def contexts_for_tokens(tokens: list[int]) -> list[tuple[int, int, int]]:
    out = []
    for i, tok in enumerate(tokens):
        ctx = [tok, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID]
        cut = False
        for s in (1, 2):
            pos = i - s
            pred = tokens[pos] if pos >= 0 else -1
            cut = cut or pred < 0 or pred == PLE_EOS_TOKEN_ID
            ctx[s] = PLE_EOS_TOKEN_ID if cut else pred
        out.append(tuple(ctx))
    return out


def build_records(split: str, wanted: set[int], domains: dict[str, str] | None = None) -> list[tuple[int, tuple[int, int, int], int, str]]:
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    records = []
    for domain, rel in (domains or p3.DOMAINS).items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        part = text[:len(text) // 2] if split == "calibration" else text[len(text) // 2:]
        tokens = tokenizer.encode(part, add_special_tokens=False).ids
        rows, _ = ple_rows_for_tokens(tokens)
        contexts = contexts_for_tokens(tokens)
        for i, ctx in enumerate(contexts):
            for h in range(16):
                row = int(rows[i, h])
                if row in wanted:
                    records.append((h, ctx, row, domain))
    return records


def runtime_probe_records(chunk_tokens: int = 256) -> list[tuple[int, tuple[int, int, int], int, str]]:
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    records = []
    probe_dir = ROOT / "data" / "phase3" / "cpu2"
    for path in sorted(probe_dir.glob("*_heldout512.txt")):
        tokens = tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False).ids
        domain = path.name.removesuffix("_heldout512.txt")
        for chunk in range(len(tokens) // chunk_tokens):
            part = tokens[chunk * chunk_tokens : (chunk + 1) * chunk_tokens]
            rows, _ = ple_rows_for_tokens(part)
            contexts = contexts_for_tokens(part)
            for i, ctx in enumerate(contexts):
                for h in range(16):
                    records.append((h, ctx, int(rows[i, h]), domain))
    return records


def load_token_embedding_rows(token_ids: np.ndarray) -> np.ndarray:
    cache = p3.CACHE / "token_embd_rows.npz"
    if cache.exists():
        z = np.load(cache)
        if set(int(x) for x in token_ids).issubset(set(int(x) for x in z["token_ids"].tolist())):
            return z["rows"], z["token_ids"]
    reader = GGUFReader(CORE)
    tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
    uniq = np.array(sorted(set(int(x) for x in token_ids)), dtype=np.int32)
    raw = np.asarray(tensor.data[uniq])
    u16 = raw.view("<u2").reshape(len(uniq), 2048)
    rows = (u16.astype(np.uint32) << 16).view(np.float32).copy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, token_ids=uniq, rows=rows)
    return rows, uniq


def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-5
    Xs = (X - mean) / std
    Xa = np.concatenate([Xs, np.ones((len(Xs), 1), dtype=np.float32)], axis=1)
    a = Xa.T @ Xa + alpha * np.eye(Xa.shape[1], dtype=np.float32)
    b = Xa.T @ Y
    w = np.linalg.solve(a, b).astype(np.float32)
    return w, mean.astype(np.float32), std.astype(np.float32)


def ridge_predict(X: np.ndarray, w: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xs = (X - mean) / std
    Xa = np.concatenate([Xs, np.ones((len(Xs), 1), dtype=np.float32)], axis=1)
    return p3.bf16_round(Xa @ w)


def elm_fit(X: np.ndarray, Y: np.ndarray, hidden: int, seed: int, alpha: float) -> dict:
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-5
    Xs = (X - mean) / std
    rng = np.random.default_rng(seed)
    w1 = (rng.normal(size=(X.shape[1], hidden)) / np.sqrt(X.shape[1])).astype(np.float32)
    b1 = (rng.normal(scale=0.15, size=hidden)).astype(np.float32)
    h = np.tanh(Xs @ w1 + b1)
    ha = np.concatenate([h, np.ones((len(h), 1), dtype=np.float32)], axis=1)
    a = ha.T @ ha + alpha * np.eye(ha.shape[1], dtype=np.float32)
    w2 = np.linalg.solve(a, ha.T @ Y).astype(np.float32)
    return {"w2": w2, "mean": mean.astype(np.float32), "std": std.astype(np.float32), "input_dim": X.shape[1], "hidden": hidden, "seed": seed}


def elm_predict(X: np.ndarray, obj: dict) -> np.ndarray:
    Xs = (X - obj["mean"]) / obj["std"]
    rng = np.random.default_rng(obj["seed"])
    w1 = (rng.normal(size=(obj["input_dim"], obj["hidden"])) / np.sqrt(obj["input_dim"])).astype(np.float32)
    b1 = (rng.normal(scale=0.15, size=obj["hidden"])).astype(np.float32)
    h = np.tanh(Xs @ w1 + b1)
    ha = np.concatenate([h, np.ones((len(h), 1), dtype=np.float32)], axis=1)
    return p3.bf16_round(ha @ obj["w2"])


def rel_errors(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - y, axis=1) / (np.linalg.norm(y, axis=1) + 1e-20)


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    fit_set = {int(x) for x in fit_ids.tolist()}
    eval_set = {int(x) for x in eval_ids.tolist()}
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    targets_all = p3.bf16_u16_to_f32(u16).reshape(len(all_ids), p3.WIDTH).copy()

    train_records = build_records("calibration", fit_set)
    eval_records = build_records("heldout", eval_set)
    runtime_records = runtime_probe_records()
    # One row can theoretically have colliding contexts; keep all training pairs, but use first eval mapping.
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    token_id_set = {PLE_EOS_TOKEN_ID}
    token_domains = dict(p3.DOMAINS)
    english_path = ROOT / "data" / "phase2b" / "english_2048.txt"
    if english_path.exists():
        token_domains["english"] = "data/phase2b/english_2048.txt"
    for rel in token_domains.values():
        token_id_set.update(tokenizer.encode((ROOT / rel).read_text(encoding="utf-8"), add_special_tokens=False).ids)
    token_id_set.update(x for _, ctx, _, _ in train_records + eval_records + runtime_records for x in ctx)
    all_token_ids = np.array(sorted(token_id_set), dtype=np.int32)
    emb_rows, emb_ids = load_token_embedding_rows(all_token_ids)
    emb_pos = {int(t): i for i, t in enumerate(emb_ids.tolist())}
    emb = emb_rows

    rng = np.random.default_rng(SEED)
    proj = (rng.normal(size=(2048, ZDIM)) / np.sqrt(2048.0)).astype(np.float32)
    zcache: dict[int, np.ndarray] = {}

    def ztok(tok: int) -> np.ndarray:
        if tok not in zcache:
            zcache[tok] = emb[emb_pos[int(tok)]] @ proj
        return zcache[tok]

    def features(ctx: tuple[int, int, int], ngram: int) -> np.ndarray:
        z = [ztok(ctx[i]) for i in range(ngram)]
        if ngram == 2:
            return np.concatenate([z[0], z[1], z[0] * z[1]]).astype(np.float32)
        return np.concatenate([z[0], z[1], z[2], z[0] * z[1], z[0] * z[2], z[1] * z[2]]).astype(np.float32)

    def head_features(base: np.ndarray, head: int) -> np.ndarray:
        onehot = np.zeros(8, dtype=np.float32)
        onehot[head % 8] = 1.0
        return np.concatenate([base, onehot]).astype(np.float32)

    def head_interaction_features(base: np.ndarray, head: int) -> np.ndarray:
        onehot = np.zeros(8, dtype=np.float32)
        onehot[head % 8] = 1.0
        return np.concatenate([base, onehot, np.kron(onehot, base)]).astype(np.float32)

    def xy(records: list[tuple[int, tuple[int, int, int], int, str]], ngram: int):
        sel = [r for r in records if (r[0] < 8) == (ngram == 2)]
        X = np.stack([features(r[1], ngram) for r in sel])
        Xh = np.stack([head_features(features(r[1], ngram), r[0]) for r in sel])
        Xi = np.stack([head_interaction_features(features(r[1], ngram), r[0]) for r in sel])
        Y = np.stack([targets_all[pos[r[2]]] for r in sel])
        return sel, X, Xh, Xi, Y

    train_pairs = {(h, ctx[:2 if h < 8 else 3]) for h, ctx, _, _ in train_records}
    output_rows = {}
    metrics = {}
    eval_recon_methods = {}
    serialized = {}
    predictions_for_eval = {}
    fitted_models = {}

    for ngram in (2, 3):
        tr, xtr, xtrh, xtri, ytr = xy(train_records, ngram)
        evr, xev, xevh, xevi, yev = xy(eval_records, ngram)
        mean_pred = np.repeat(ytr.mean(axis=0, keepdims=True), len(yev), axis=0)
        methods = {"mean": mean_pred}
        w, fm, fs = ridge_fit(xtr, ytr, alpha=10.0)
        w = p3.bf16_round(w)
        methods["linear_ridge"] = ridge_predict(xev, w, fm, fs)
        fitted_models[(ngram, "linear_ridge")] = (w, fm, fs)
        wi, fmi, fsi = ridge_fit(xtri, ytr, alpha=10.0)
        wi = p3.bf16_round(wi)
        methods["head_linear_ridge"] = ridge_predict(xevi, wi, fmi, fsi)
        fitted_models[(ngram, "head_linear_ridge")] = (wi, fmi, fsi)
        elm = elm_fit(xtr, ytr, HIDDEN, SEED + ngram, alpha=10.0)
        elm["w2"] = p3.bf16_round(elm["w2"])
        methods["elm512_ridge"] = elm_predict(xev, elm)
        fitted_models[(ngram, "elm512_ridge")] = elm
        hel = elm_fit(xtrh, ytr, HIDDEN, SEED + 100 + ngram, alpha=10.0)
        hel["w2"] = p3.bf16_round(hel["w2"])
        methods["head_elm512_ridge"] = elm_predict(xevh, hel)
        fitted_models[(ngram, "head_elm512_ridge")] = hel
        seen = np.array([(r[0], r[1][:ngram]) in train_pairs for r in evr], dtype=bool)
        metrics[str(ngram)] = {"train_records": len(tr), "eval_records": len(evr), "eval_seen_pair_fraction": float(seen.mean())}
        for name, pred in methods.items():
            er = rel_errors(yev, pred)
            metrics[str(ngram)][name] = {
                "relative_l2_mean": float(er.mean()),
                "relative_l2_p90": float(np.percentile(er, 90)),
                "seen_relative_l2_mean": float(er[seen].mean()) if np.any(seen) else None,
                "unseen_relative_l2_mean": float(er[~seen].mean()) if np.any(~seen) else None,
            }
        input_dim = xtr.shape[1]
        head_input_dim = xtrh.shape[1]
        interaction_input_dim = xtri.shape[1]
        linear_params = (input_dim + 1) * 128 + 2 * input_dim + 2 * 128
        head_linear_params = (interaction_input_dim + 1) * 128 + 2 * interaction_input_dim + 2 * 128
        elm_params = (HIDDEN + 1) * 128 + 2 * input_dim + 2 * 128
        head_elm_params = (HIDDEN + 1) * 128 + 2 * head_input_dim + 2 * 128
        serialized[str(ngram)] = {
            "input_dim": input_dim,
            "head_input_dim": head_input_dim,
            "interaction_input_dim": interaction_input_dim,
            "linear_ridge_bf16_bytes": int(linear_params * 2),
            "head_linear_ridge_bf16_bytes": int(head_linear_params * 2),
            "elm512_ridge_bf16_bytes": int(elm_params * 2),
            "head_elm512_ridge_bf16_bytes": int(head_elm_params * 2),
            "random_projection": "seed-regenerated 2048x32 Gaussian projection; no table payload, decoder compute overhead",
        }
        for name, pred in methods.items():
            if name == "mean":
                continue
            for r, yhat in zip(evr, pred):
                predictions_for_eval.setdefault(name, {})[r[2]] = p3.bf16_round(yhat.astype(np.float32))

        rt = []
        seen_rt = set()
        for r in runtime_records:
            if (r[0] < 8) != (ngram == 2):
                continue
            key = (r[0], r[1])
            if key not in seen_rt:
                seen_rt.add(key)
                rt.append(r)
        if rt:
            rt_base = [features(r[1], ngram) for r in rt]
            xrt = np.stack(rt_base)
            xrt_h = np.stack([head_features(base, r[0]) for base, r in zip(rt_base, rt)])
            xrt_i = np.stack([head_interaction_features(base, r[0]) for base, r in zip(rt_base, rt)])
            runtime_preds = {
                "linear_ridge": ridge_predict(xrt, *fitted_models[(ngram, "linear_ridge")]),
                "head_linear_ridge": ridge_predict(xrt_i, *fitted_models[(ngram, "head_linear_ridge")]),
                "elm512_ridge": elm_predict(xrt, fitted_models[(ngram, "elm512_ridge")]),
                "head_elm512_ridge": elm_predict(xrt_h, fitted_models[(ngram, "head_elm512_ridge")]),
            }
            for name, pred in runtime_preds.items():
                byrow = predictions_for_eval.setdefault(name, {})
                for r, yhat in zip(rt, pred):
                    byrow.setdefault(r[2], p3.bf16_round(yhat.astype(np.float32)))

    # Evaluate replacement quality on the same heldout row sample used by all compression methods.
    projm, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    eval_pos = [pos[int(r)] for r in eval_ids.tolist()]
    ev_target = targets_all[eval_pos].copy()
    csv_records = []
    for name, byrow in predictions_for_eval.items():
        recon = np.zeros_like(ev_target)
        missing = 0
        for i, row in enumerate(eval_ids.tolist()):
            if int(row) in byrow:
                recon[i] = byrow[int(row)]
            else:
                missing += 1
        total_bytes = sum(serialized[str(n)][f"{name}_bf16_bytes"] for n in (2, 3)) + 64
        rec = p3.evaluate_method(
            f"compositional_{name}", "compositional replacement", ev_target, recon, eval_ids,
            counts_lookup, domain_counts, projm, hs, total_bytes / p3.TOTAL_ROWS, 0, 0.0,
            "compute_from_token_embeddings_no_table", f"seeded projection plus serialized decoder; missing eval mappings {missing}",
        )
        rec["total_bytes"] = float(total_bytes)
        rec["total_gib"] = float(total_bytes / 1024**3)
        rec["compression_vs_bf16"] = float((p3.TOTAL_ROWS * 256.0) / total_bytes)
        csv_records.append(rec)

    out = outdir / "ple_compositional_results.csv"
    fieldnames = sorted({k for r in csv_records for k in r})
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_records)
    # Precompute linear-ridge predictions for distinct rows touched by heldout traces
    # and by the chunked end-to-end probes. This is only a patch-evaluation convenience:
    # in a real runtime the same values would be computed directly from token context, not stored per row.
    heldout_row_set = {int(r) for d in traces.values() for r in d["heldout"]["row_ids"].tolist()}
    prediction_domains = dict(p3.DOMAINS)
    if english_path.exists():
        prediction_domains["english"] = "data/phase2b/english_2048.txt"
        english_text = english_path.read_text(encoding="utf-8")
        english_tokens = tokenizer.encode(english_text[len(english_text) // 2:], add_special_tokens=False).ids
        english_rows, _ = ple_rows_for_tokens(english_tokens)
        heldout_row_set.update(int(x) for x in np.unique(english_rows.reshape(-1)).tolist())
    all_heldout_records = build_records("heldout", heldout_row_set, domains=prediction_domains) + runtime_records
    linear_all = {"linear_ridge": {}, "head_linear_ridge": {}}
    for ngram in (2, 3):
        sel = [r for r in all_heldout_records if (r[0] < 8) == (ngram == 2)]
        if not sel:
            continue
        base_all = [features(r[1], ngram) for r in sel]
        xall = np.stack(base_all)
        xalli = np.stack([head_interaction_features(base, r[0]) for base, r in zip(base_all, sel)])
        w, fm, fs = fitted_models[(ngram, "linear_ridge")]
        pall = ridge_predict(xall, w, fm, fs)
        wi, fmi, fsi = fitted_models[(ngram, "head_linear_ridge")]
        palli = ridge_predict(xalli, wi, fmi, fsi)
        for r, yhat, yhati in zip(sel, pall, palli):
            linear_all["linear_ridge"][r[2]] = p3.bf16_round(yhat.astype(np.float32))
            linear_all["head_linear_ridge"][r[2]] = p3.bf16_round(yhati.astype(np.float32))
    state = {
        "compositional_linear_ridge": {"row_predictions": linear_all["linear_ridge"]},
        "compositional_head_linear_ridge": {"row_predictions": linear_all["head_linear_ridge"]},
    }
    state_path = outdir / "ple_compositional_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    runtime_row_contexts = {}
    for h, ctx, row, _domain in runtime_records:
        runtime_row_contexts.setdefault(row, set()).add((h, ctx))
    result = {
        "metrics": metrics,
        "serialized": serialized,
        "zdim": ZDIM,
        "hidden": HIDDEN,
        "runtime_probe_unique_rows": len(runtime_row_contexts),
        "runtime_probe_collision_rows": sum(1 for contexts in runtime_row_contexts.values() if len(contexts) > 1),
        "note": "rows are predicted from existing token embeddings and n-gram context; heldout pairs mostly unseen, so this tests compositional generalization",
    }
    (outdir / "compositional_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"records": len(csv_records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
