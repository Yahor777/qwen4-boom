#!/usr/bin/env python3
"""Evaluate deployable-feature predictability of QMoE downstream tail errors."""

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
TOKENWISE = ROOT / "results/phase8/reference_correct/TOKENWISE_LOGITS_QUALITY.csv"
DUMP = Path("/home/ubuntu/data/phase7_actual/activation_dump_l10")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
LAYER = 10
WIDTH = 2048


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_hash(path):
    h = sha256_file(path)
    return "sha256:" + ":".join(h[i:i+8] for i in range(0, 64, 8))


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def corpus_order_arrays():
    xnp_raw = np.array(np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    ids_raw = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)
    raw_to_pos = []
    for chunk in range(5):
        for row in range(512):
            if chunk < 4:
                seq = row // 128
                raw_to_pos.append(seq * 512 + chunk * 128 + (row % 128))
            else:
                raw_to_pos.append(2048 + row)
    raw_to_pos = np.array(raw_to_pos, dtype=np.int64)
    xnp = np.empty_like(xnp_raw)
    ids = np.empty_like(ids_raw)
    xnp[raw_to_pos] = xnp_raw
    ids[raw_to_pos] = ids_raw
    return xnp, ids


def load_quality():
    rows = []
    with TOKENWISE.open() as f:
        for row in csv.DictReader(f):
            if row["candidate_id"] == "actual_qmoe_replacement":
                rows.append({
                    "pos": int(row["token_position"]),
                    "domain": row["domain"],
                    "kl": float(row["kl"]),
                    "delta_nll": float(row["delta_nll"]),
                })
    return rows


def compute_features(xnp):
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    t0 = time.perf_counter()
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    router = torch.tensor(np.array(tm[f"blk.{LAYER}.ffn_gate_inp.weight"].data, dtype=np.float32), device=dev)
    x = torch.tensor(xnp, device=dev)
    logits = x @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    p = torch.exp(logits)
    p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-30)
    srt = torch.sort(p, dim=1, descending=True).values
    entropy = -(p * torch.log(p.clamp_min(1e-30))).sum(dim=1) / torch.log(torch.tensor(256.0, device=dev))
    top8 = srt[:, :8].sum(dim=1)
    rms = torch.sqrt((x * x).mean(dim=1))
    feats = torch.stack([
        rms,
        srt[:, 0],
        srt[:, 0] - srt[:, 1],
        entropy,
        top8,
    ], dim=1).cpu().numpy()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return feats, time.perf_counter() - t0


def pr_auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def evaluate(scores, kl, labels, budgets=(0.10, 0.20)):
    n = len(kl)
    total_kl = float(np.sum(kl))
    out = {}
    for budget in budgets:
        k = max(1, int(math_ceil(n * budget)))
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


def math_ceil(x):
    return int(np.ceil(x))


def main():
    rows = load_quality()
    xnp, _ids = corpus_order_arrays()
    feats, feature_wall = compute_features(xnp)
    pos = np.array([r["pos"] for r in rows], dtype=np.int64)
    domains = np.array([r["domain"] for r in rows])
    kl = np.array([r["kl"] for r in rows], dtype=np.float64)
    f = feats[pos]
    local = (pos % 512) / 511.0
    Xbase = np.column_stack([f, local])
    names = ["activation_rms", "router_top1_prob", "router_margin_prob", "router_entropy_norm", "router_top8_mass", "local_pos_norm"]

    out_rows = []
    summary_domains = {}
    for holdout in sorted(set(domains)):
        test = domains == holdout
        train = ~test
        if np.sum(test) < 10 or np.sum(train) < 100:
            continue
        threshold = float(np.quantile(kl[train], 0.90))
        ytr = (kl[train] >= threshold).astype(int)
        yte = (kl[test] >= threshold).astype(int)

        scaler = StandardScaler().fit(Xbase[train])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
        clf.fit(scaler.transform(Xbase[train]), ytr)
        combined = clf.decision_function(scaler.transform(Xbase[test]))
        rng = np.random.default_rng(20261210)
        methods = {
            "combined_deployable_features": combined,
            "router_margin_low": -Xbase[test, names.index("router_margin_prob")],
            "router_entropy_high": Xbase[test, names.index("router_entropy_norm")],
            "activation_rms_high": Xbase[test, names.index("activation_rms")],
            "random_control": rng.random(np.sum(test)),
        }
        summary_domains[holdout] = {"sample_count": int(np.sum(test)), "tail_threshold_from_train": threshold, "positive_count": int(np.sum(yte))}
        for method, score in methods.items():
            base = {
                "holdout_domain": holdout,
                "method": method,
                "sample_count": int(np.sum(test)),
                "positive_count": int(np.sum(yte)),
                "tail_threshold_from_train": threshold,
                "pr_auc": pr_auc(yte, score),
                "evidence": "MEASURED offline oracle evaluation using only compressed-runtime-available inputs; no teacher residual/logits/future KL",
            }
            for budget, m in evaluate(score, kl[test], yte).items():
                out_rows.append({**base, "budget_fraction": budget, **m})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "TAIL_PREDICTION.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    summary = {
        "classification": "MEASURED offline tail-prediction diagnostic; deployable-input restriction enforced",
        "feature_names": names,
        "feature_extraction_wall_s_includes_cpu_gguf_load_and_small_gpu_matmul": feature_wall,
        "target": "top-decile downstream KLD tail for actual_qmoe_replacement against native IQ3 controlled reference; threshold fitted only on training domains",
        "split": "leave-one-independent-domain-document-out; no validation/test positions used to fit coefficients or threshold",
        "input_provenance_sha256": {
            "activation_dump": provenance_hash(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin"),
            "tokenwise_quality": provenance_hash(TOKENWISE),
            "core_gguf": provenance_hash(CORE),
        },
        "domains": summary_domains,
        "limitations": [
            "tail target is QMoE replacement error against native IQ3, not full BF16 autoregressive error",
            "Phase6 corpus domains are independent documents but corpus is small",
            "draft-confidence/final-logit-entropy features were not included because dense candidate logits were not captured for all positions",
        ],
    }
    (OUT / "TAIL_PREDICTION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"rows": len(out_rows), "feature_wall_s": feature_wall, "domains": summary_domains}))


if __name__ == "__main__":
    main()
