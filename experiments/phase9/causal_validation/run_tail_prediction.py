#!/usr/bin/env python3
"""Evaluate deployable-feature predictability of Scalar1-PLE downstream tail errors."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
OUT = ROOT / "results/phase9/causal_validation"
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE_GGUF = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
TOKENS_CSV = Path("/home/ubuntu/data/phase9_causal/ple_causal/quantized_quantized/tokens.csv")
PLE_CAPTURE = OUT / "compact_capture/ple_independent_compact_capture.npz"
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
CENTERS1 = np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_hash(path):
    h = sha256_file(path)
    return "sha256:" + ":".join(h[i:i+8] for i in range(0, 64, 8))


def bf16_round(arr):
    x = np.asarray(arr, dtype=np.float32)
    bits = x.view(np.uint32)
    rounded = (bits + ((bits >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7fff)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def bf16_u16_to_f32(arr):
    return (arr.astype(np.uint32) << 16).view(np.float32)


def scalar1_quantize_rows(exact):
    rows = exact.astype(np.float32, copy=True)
    ss = np.sum(rows.astype(np.float64) * rows.astype(np.float64), axis=1)
    scales = bf16_round(np.sqrt(ss / 128.0) + 1e-20).astype(np.float32)
    boundary = float((CENTERS1[0] + CENTERS1[1]) * 0.5)
    idx = (rows / scales[:, None] >= boundary).astype(np.int32)
    vals = CENTERS1[idx] * scales[:, None]
    return bf16_round(vals).astype(np.float32), scales


def load_labels():
    rows = []
    with TOKENS_CSV.open() as f:
        for row in csv.DictReader(f):
            rows.append({"pos": int(row["global_pos"]), "kl": float(row["kld"]), "domain": DOMAINS[int(row["global_pos"]) // 512]})
    return rows


def quantized_embeddings():
    z = np.load(PLE_CAPTURE, allow_pickle=True)
    rowids = z["ple_row_ids"]
    token_ids = z["token_ids"]
    from gguf import GGUFReader
    reader = GGUFReader(str(PLE_GGUF))
    table = reader.tensors[0].data
    unique = np.unique(rowids.reshape(-1))
    rowmap = {int(r): i for i, r in enumerate(unique)}
    exact_rows = np.empty((len(unique), 128), dtype=np.float32)
    for i, rid in enumerate(unique):
        exact_rows[i] = bf16_u16_to_f32(table[int(rid)].view("<u2"))
    flat_exact = exact_rows[[rowmap[int(r)] for r in rowids.reshape(-1)]]
    flat_q, flat_scales = scalar1_quantize_rows(flat_exact)
    qemb = flat_q.reshape(len(rowids), 2048)
    scales = flat_scales.reshape(len(rowids), 16)
    return qemb, scales, rowids, token_ids


def compute_features(qemb, scales, rowids, token_ids):
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key_u16 = tm["blk.1.ple_key.weight"].data.view("<u2").reshape(8192, 2048)
    value_u16 = tm["blk.1.ple_value.weight"].data.view("<u2").reshape(2048, 2048)
    wk = torch.tensor(bf16_u16_to_f32(key_u16), device=dev)
    wv = torch.tensor(bf16_u16_to_f32(value_u16), device=dev)
    x = torch.tensor(qemb, device=dev)
    t0 = time.perf_counter()
    key = (x @ wk.T).cpu().numpy()
    value = (x @ wv.T).cpu().numpy()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    pos = np.arange(len(qemb))
    local = (pos % 512) / 511.0
    feats = np.column_stack([
        np.sqrt(np.mean(qemb * qemb, axis=1)),
        scales.mean(axis=1), scales.std(axis=1), scales.min(axis=1), scales.max(axis=1),
        np.sqrt(np.mean(key * key, axis=1)),
        np.sqrt(np.mean(value * value, axis=1)),
        local,
        (token_ids == 17317).astype(np.float32),
    ]).astype(np.float32)
    names = [
        "quantized_embedding_rms", "scalar_scale_mean", "scalar_scale_std", "scalar_scale_min", "scalar_scale_max",
        "quantized_key_rms", "quantized_value_rms", "local_pos_norm", "current_token_is_boundary_marker",
    ]
    return feats, names, wall


def pr_auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def evaluate(scores, kl, labels, budgets=(0.10, 0.20)):
    n = len(kl)
    total_kl = float(np.sum(kl))
    out = {}
    for budget in budgets:
        k = max(1, int(np.ceil(n * budget)))
        idx = np.argsort(-scores)[:k]
        mask = np.zeros(n, dtype=bool); mask[idx] = True
        tp = int(np.sum(mask & labels.astype(bool)))
        fp = int(np.sum(mask & ~labels.astype(bool)))
        fn = int(np.sum(~mask & labels.astype(bool)))
        out[budget] = {
            "intervention_count": k,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "false_negative_rate": fn / max(tp + fn, 1),
            "kl_capture_fraction": float(np.sum(kl[idx]) / total_kl) if total_kl > 0 else float("nan"),
            "mean_kl_selected": float(np.mean(kl[idx])),
            "mean_kl_unselected": float(np.mean(kl[~mask])) if np.any(~mask) else float("nan"),
        }
    return out


def main():
    labels_rows = load_labels()
    qemb, scales, rowids, token_ids = quantized_embeddings()
    Xbase, names, projection_wall = compute_features(qemb, scales, rowids, token_ids)
    pos = np.array([r["pos"] for r in labels_rows], dtype=np.int64)
    domains = np.array([r["domain"] for r in labels_rows])
    kl = np.array([r["kl"] for r in labels_rows], dtype=np.float64)
    X = Xbase[pos]

    out_rows = []
    domain_summary = {}
    for holdout in DOMAINS:
        test = domains == holdout
        train = ~test
        threshold = float(np.quantile(kl[train], 0.90))
        ytr = (kl[train] >= threshold).astype(int)
        yte = (kl[test] >= threshold).astype(int)
        scaler = StandardScaler().fit(X[train])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
        clf.fit(scaler.transform(X[train]), ytr)
        combined = clf.decision_function(scaler.transform(X[test]))
        rng = np.random.default_rng(20261210)
        def oriented(column):
            train_score = X[train, names.index(column)]
            if float(np.std(train_score)) == 0.0:
                sign = 1.0
            else:
                corr = float(np.corrcoef(train_score, np.log1p(kl[train]))[0, 1])
                sign = 1.0 if not np.isfinite(corr) or corr >= 0.0 else -1.0
            return sign * X[test, names.index(column)]

        methods = {
            "combined_deployable_features": combined,
            "quantized_embedding_rms_train_oriented": oriented("quantized_embedding_rms"),
            "scalar_scale_mean_train_oriented": oriented("scalar_scale_mean"),
            "quantized_value_rms_train_oriented": oriented("quantized_value_rms"),
            "random_control": rng.random(np.sum(test)),
        }
        domain_summary[holdout] = {"sample_count": int(np.sum(test)), "tail_threshold_from_train": threshold, "positive_count": int(np.sum(yte))}
        for method, score in methods.items():
            base = {
                "holdout_domain": holdout,
                "method": method,
                "sample_count": int(np.sum(test)),
                "positive_count": int(np.sum(yte)),
                "tail_threshold_from_train": threshold,
                "pr_auc": pr_auc(yte, score),
                "evidence": "MEASURED offline oracle evaluation using only compressed-runtime-available PLE inputs; no teacher residual/logits/future KL",
            }
            for budget, m in evaluate(score, kl[test], yte).items():
                out_rows.append({**base, "budget_fraction": budget, **m})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "TAIL_PREDICTION.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(out_rows)
    summary = {
        "classification": "MEASURED offline tail-prediction diagnostic; deployable-input restriction enforced",
        "feature_names": names,
        "feature_extraction_projection_wall_s": projection_wall,
        "target": "top-decile downstream KLD tail for Scalar1 quantized_quantized PLE against exact-PLE controlled reference; threshold fitted only on training documents",
        "split": "leave-one-independent-document-out; each domain is one independently reset 512-token document in the Phase8 balanced corpus",
        "input_provenance_sha256": {
            "ple_gguf": provenance_hash(PLE_GGUF),
            "core_gguf": provenance_hash(CORE),
            "quantized_quantized_tokens": provenance_hash(TOKENS_CSV),
        },
        "domains": domain_summary,
        "supersedes": "the initial QMoE leave-one-domain evaluation on the Phase6 corpus was context-contaminated because multiple domain documents share each 512-token evaluation chunk; it is not used as evidence",
        "limitations": [
            "one document per domain; cross-domain generalization remains weak evidence",
            "draft-confidence/final-logit-entropy features were not available for all positions",
            "gate statistics are not included because raw gate dumps lack complete position attribution",
        ],
    }
    (OUT / "TAIL_PREDICTION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"rows": len(out_rows), "projection_wall_s": projection_wall, "domains": domain_summary}))


if __name__ == "__main__":
    main()
