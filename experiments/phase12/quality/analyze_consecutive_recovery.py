#!/usr/bin/env python3
"""Analyze Phase12 consecutive captures and train bounded low-rank recovery adapters."""

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase12/quality"
RESEARCH = ROOT / "research/phase12/quality"
DATA = Path("/home/ubuntu/data/phase12_quality")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_consecutive_capture import load_activation_dump, load_moe_capture, sha256_file, save_accounting, require_budget, CHUNKS, WIDTH, LAYERS, CORPUS

HIDDEN_WIDTH = 8192
NPOS = CHUNKS * 512
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
TRAIN_CHUNKS = {0, 1, 2, 3}
VAL_CHUNKS = {4, 5, 6}
RANK = 16
EPOCHS = 200
LR = 0.03
SEED = 20261210


def domain(pos):
    return DOMAINS[min(pos // 512, len(DOMAINS) - 1)]


def split(pos):
    return "calibration" if pos // 512 in TRAIN_CHUNKS else "validation"


def rel_rows(a, b):
    return np.linalg.norm(b - a, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-20)


def load_hidden(run, layer):
    path = DATA / run / "hidden" / f"probe_layer{layer}.f32"
    expected = NPOS * HIDDEN_WIDTH * 4
    if not path.exists() or path.stat().st_size != expected:
        raise RuntimeError(f"bad hidden capture {path}: size {path.stat().st_size if path.exists() else 'missing'} expected {expected}")
    return np.array(np.memmap(path, dtype=np.float32, mode="r").reshape(NPOS, HIDDEN_WIDTH))


def summarize_by_domain(vals, prefix):
    rows = []
    for di, dom in enumerate(DOMAINS):
        sel = np.arange(di * 512, (di + 1) * 512)
        xs = vals[sel]
        rows.append({
            "domain": dom,
            "split": split(di * 512),
            f"{prefix}_mean": float(xs.mean()),
            f"{prefix}_p90": float(np.quantile(xs, 0.9)),
            f"{prefix}_max": float(xs.max()),
        })
    rows.append({
        "domain": "MEAN_OF_DOMAINS",
        "split": "all",
        f"{prefix}_mean": float(np.mean([r[f"{prefix}_mean"] for r in rows])),
        f"{prefix}_p90": float(np.mean([r[f"{prefix}_p90"] for r in rows])),
        f"{prefix}_max": float(max(r[f"{prefix}_max"] for r in rows)),
    })
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def router_matrices():
    cache = DATA / "router_matrices_l9_10_11.npy"
    if cache.exists():
        return np.load(cache)
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    arr = np.stack([np.array(tm[f"blk.{layer}.ffn_gate_inp.weight"].data, dtype=np.float32) for layer in LAYERS])
    np.save(cache, arr)
    return arr


def router_stats():
    routers = router_matrices()
    rows = []
    for li, layer in enumerate(LAYERS):
        xr, ir = load_activation_dump(DATA / "reference_imatrix", layer)
        xs, is_ = load_activation_dump(DATA / "student_imatrix", layer)
        if xr.shape != xs.shape or ir.shape != is_.shape:
            raise RuntimeError(f"student/reference activation shape mismatch layer{layer}")
        router = routers[li]
        def probs(x):
            z = x @ router.T
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        pr = probs(xr); ps = probs(xs)
        top1 = (ir[:, 0] == is_[:, 0]).astype(np.float32)
        overlap = np.array([len(set(ir[i]) & set(is_[i])) / 8.0 for i in range(NPOS)], dtype=np.float32)
        l1 = 0.5 * np.abs(pr - ps).sum(axis=1)
        input_rel = rel_rows(xr, xs)
        for di, dom in enumerate(DOMAINS):
            sel = np.arange(di * 512, (di + 1) * 512)
            rows.append({
                "layer": layer, "domain": dom, "split": split(di * 512),
                "top1_changed_rate": float(1.0 - top1[sel].mean()),
                "top8_mean_overlap": float(overlap[sel].mean()),
                "router_weight_l1_mean": float(l1[sel].mean()),
                "ffn_input_relative_l2_mean": float(input_rel[sel].mean()),
                "evidence": "MEASURED controlled-surrogate captured router inputs/ids; router probabilities reconstructed from runtime F32 router matrix",
            })
    write_csv(OUT / "CONSECUTIVE_ROUTER_CHANGES.csv", rows)
    return rows


def propagation_stats():
    hidden_rows = []
    moe_rows = []
    for layer in LAYERS:
        hr = load_hidden("reference_perplexity", layer)
        hs = load_hidden("student_perplexity", layer)
        rel = rel_rows(hr, hs)
        for rec in summarize_by_domain(rel, "hidden_relative_l2"):
            rec.update({"layer": layer, "evidence": "MEASURED paired controlled-surrogate hidden states"})
            hidden_rows.append(rec)
        yr = load_moe_capture(DATA / "reference_perplexity", layer)
        ys = load_moe_capture(DATA / "student_perplexity", layer)
        mrel = rel_rows(yr, ys)
        for rec in summarize_by_domain(mrel, "moe_relative_l2"):
            rec.update({"layer": layer, "evidence": "MEASURED paired controlled-surrogate routed mixture outputs before shared-expert addition"})
            moe_rows.append(rec)
    write_csv(OUT / "CONSECUTIVE_HIDDEN_PROPAGATION.csv", hidden_rows)
    write_csv(OUT / "CONSECUTIVE_MOE_PROPAGATION.csv", moe_rows)
    return hidden_rows, moe_rows


def train_lowrank(x, target, rank=RANK, epochs=EPOCHS, lr=LR):
    require_budget(2.0)
    import torch
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_pos = np.array([p for p in range(NPOS) if p // 512 in TRAIN_CHUNKS], dtype=np.int64)
    xt = torch.tensor(x[train_pos], dtype=torch.float32, device=dev)
    yt = torch.tensor(target[train_pos], dtype=torch.float32, device=dev)
    xm = xt.mean(dim=0, keepdim=True)
    ym = yt.mean(dim=0, keepdim=True)
    xscale = xt.std().clamp_min(1e-6)
    yscale = yt.std().clamp_min(1e-6)
    xn = (xt - xm) / xscale
    yn = (yt - ym) / yscale
    v = torch.nn.Linear(WIDTH, rank, bias=False, device=dev)
    u = torch.nn.Linear(rank, WIDTH, bias=False, device=dev)
    with torch.no_grad():
        v.weight.mul_(0.02)
        u.weight.mul_(0.02)
    opt = torch.optim.Adam(list(v.parameters()) + list(u.parameters()), lr=lr)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred = u(v(xn))
        loss = torch.mean((pred - yn) ** 2)
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_wall = time.perf_counter() - t0
    with torch.no_grad():
        xall = torch.tensor(x, dtype=torch.float32, device=dev)
        predn = u(v((xall - xm) / xscale))
        pred = predn * yscale + ym
        pred_np = pred.cpu().numpy().astype(np.float32)
        vn = v.weight.detach().cpu().numpy().T.copy()
        un = u.weight.detach().cpu().numpy().copy()
        # Fold input normalization into V and output normalization into U; keep explicit bias.
        v_fold = (vn / float(xscale)).astype(np.float32)
        u_fold = (un * float(yscale)).astype(np.float32)
        bias = (ym.reshape(-1).cpu().numpy() - xm.reshape(-1).cpu().numpy() @ v_fold @ u_fold.T).astype(np.float32)
    return pred_np, v_fold, u_fold, bias, train_wall, dev.type


def recovery_analysis():
    xr, _idr = load_activation_dump(DATA / "reference_imatrix", 10)
    xs, _ids = load_activation_dump(DATA / "student_imatrix", 10)
    yr = load_moe_capture(DATA / "reference_perplexity", 10)
    ys = load_moe_capture(DATA / "student_perplexity", 10)
    codec_delta = np.array(np.memmap(DATA / "qmoe_replacement_delta_l10_phase8.f32", dtype=np.float32, mode="r").reshape(NPOS, WIDTH))

    variants = {
        "independent_layer_recovery_rank16": (xr, -codec_delta),
        "progressive_student_state_recovery_rank16": (xs, yr - ys),
    }
    rows = []
    adapters = {}
    total_train_wall = 0.0
    cuda_used = False
    for name, (x, target) in variants.items():
        pred, v, u, bias, wall, devtype = train_lowrank(x, target)
        total_train_wall += wall
        cuda_used = cuda_used or devtype == "cuda"
        adapters[name] = {"v": v, "u": u, "bias": bias, "input": x, "target": target, "pred": pred}
        for split_name, chunks in (("calibration", TRAIN_CHUNKS), ("validation", VAL_CHUNKS)):
            sel = np.array([p for p in range(NPOS) if p // 512 in chunks], dtype=np.int64)
            base_target = target[sel]
            base_rel = np.linalg.norm(base_target, axis=1) / np.maximum(np.linalg.norm(yr[sel], axis=1), 1e-20)
            residual_after = target[sel] - pred[sel]
            after_rel = np.linalg.norm(residual_after, axis=1) / np.maximum(np.linalg.norm(yr[sel], axis=1), 1e-20)
            rows.append({
                "variant": name, "split": split_name, "metric": "adapter_target_fit",
                "baseline_relative_l2_mean": float(base_rel.mean()),
                "corrected_relative_l2_mean": float(after_rel.mean()),
                "relative_error_reduction": float(1.0 - after_rel.mean() / max(base_rel.mean(), 1e-20)),
                "rank": RANK, "adapter_bytes": int(2 * WIDTH * RANK * 4 + WIDTH * 4),
                "training_epochs": EPOCHS, "evidence": "LOCAL_OFFLINE heldout screen; not downstream runtime evidence",
            })
    # End-point estimates on validation positions.
    sel = np.array([p for p in range(NPOS) if p // 512 in VAL_CHUNKS], dtype=np.int64)
    ind = adapters["independent_layer_recovery_rank16"]
    prog = adapters["progressive_student_state_recovery_rank16"]
    codec_base = yr + codec_delta
    codec_corr = codec_base + ind["pred"]
    prog_corr = ys + prog["pred"]
    endpoint_rows = [
        ("independent_codec_endpoint", rel_rows(yr[sel], codec_base[sel]), rel_rows(yr[sel], codec_corr[sel])),
        ("progressive_student_endpoint", rel_rows(yr[sel], ys[sel]), rel_rows(yr[sel], prog_corr[sel])),
    ]
    for name, base, corr in endpoint_rows:
        rows.append({
            "variant": name, "split": "validation", "metric": "endpoint_relative_l2_to_reference_output",
            "baseline_relative_l2_mean": float(base.mean()),
            "corrected_relative_l2_mean": float(corr.mean()),
            "relative_error_reduction": float(1.0 - corr.mean() / max(base.mean(), 1e-20)),
            "rank": RANK, "adapter_bytes": int(2 * WIDTH * RANK * 4 + WIDTH * 4),
            "training_epochs": EPOCHS, "evidence": "LOCAL_OFFLINE heldout endpoint estimate; not downstream runtime evidence",
        })
    if cuda_used:
        save_accounting(total_train_wall, 0, 0, "train_lowrank_recovery_adapters")
    for name, ad in adapters.items():
        stem = DATA / ("recovery_independent" if name.startswith("independent") else "recovery_progressive")
        ad["v"].tofile(str(stem) + "_v.f32")
        ad["u"].tofile(str(stem) + "_u.f32")
        ad["bias"].tofile(str(stem) + "_bias.f32")
    write_csv(OUT / "PROGRESSIVE_RECOVERY.csv", rows)
    meta = {
        "rank": RANK, "epochs": EPOCHS, "lr": LR, "seed": SEED,
        "split": "calibration chunks 0-3 (english/russian/python_code/math), validation chunks 4-6 (json_tool/javascript/polish)",
        "adapter_bytes_per_layer": 2 * WIDTH * RANK * 4 + WIDTH * 4,
        "files": {
            "independent": str(DATA / "recovery_independent"),
            "progressive": str(DATA / "recovery_progressive"),
        },
        "gpu_training_wall_s": total_train_wall if cuda_used else 0.0,
    }
    (OUT / "RECOVERY_TRAINING_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    return rows


def read_tokens(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def quality_matrix():
    arms = {}
    for name in ("exact_control", "student_perplexity"):
        p = DATA / name / "tokens.csv"
        if p.exists():
            arms[name] = read_tokens(p)
    if len(arms) != 2:
        return []
    rows = []
    for arm, data in arms.items():
        bypos = {int(r["global_pos"]): r for r in data}
        for di, dom in enumerate(DOMAINS):
            vals = [bypos[p] for p in sorted(bypos) if p // 512 == di]
            if not vals:
                continue
            kl = np.array([float(r["kld"]) for r in vals])
            nll = np.array([float(r["nll"]) for r in vals])
            bnll = np.array([float(r["nll_base"]) for r in vals])
            rows.append({
                "arm": arm, "domain": dom, "sample_count": len(vals),
                "mean_kl": float(kl.mean()), "p90_kl": float(np.quantile(kl, 0.9)),
                "mean_delta_nll_tail_biased": float(np.mean([float(r["delta_nll"]) for r in vals])),
                "ppl_ratio": float(math.exp(nll.mean() - bnll.mean())),
                "top1": float(np.mean([float(r["same_top"]) for r in vals])),
                "evidence": "MEASURED sequential controlled surrogate downstream logits; not full BF16/autoregressive evidence",
            })
        all_vals = list(bypos.values())
        kl = np.array([float(r["kld"]) for r in all_vals])
        rows.append({
            "arm": arm, "domain": "ALL_POOLED", "sample_count": len(all_vals),
            "mean_kl": float(kl.mean()), "p90_kl": float(np.quantile(kl, 0.9)),
            "mean_delta_nll_tail_biased": float(np.mean([float(r["delta_nll"]) for r in all_vals])),
            "ppl_ratio": float(math.exp(np.mean([float(r["nll"]) for r in all_vals]) - np.mean([float(r["nll_base"]) for r in all_vals]))),
            "top1": float(np.mean([float(r["same_top"]) for r in all_vals])),
            "evidence": "MEASURED sequential controlled surrogate downstream logits; not full BF16/autoregressive evidence",
        })
    # add unweighted mean-of-domain rows
    for arm in arms:
        ds = [r for r in rows if r["arm"] == arm and r["domain"] in DOMAINS]
        rows.append({
            "arm": arm, "domain": "MEAN_OF_DOMAINS", "sample_count": sum(r["sample_count"] for r in ds),
            "mean_kl": float(np.mean([r["mean_kl"] for r in ds])),
            "p90_kl": float(np.mean([r["p90_kl"] for r in ds])),
            "mean_delta_nll_tail_biased": float(np.mean([r["mean_delta_nll_tail_biased"] for r in ds])),
            "ppl_ratio": float(np.mean([r["ppl_ratio"] for r in ds])),
            "top1": float(np.mean([r["top1"] for r in ds])),
            "evidence": "MEASURED sequential controlled surrogate downstream logits; unweighted mean of domain rows",
        })
    write_csv(OUT / "QUALITY_MATRIX.csv", rows)
    return rows


def paired_quality_uncertainty():
    exact = {int(r["global_pos"]): float(r["kld"]) for r in read_tokens(DATA / "exact_control" / "tokens.csv")}
    student = {int(r["global_pos"]): float(r["kld"]) for r in read_tokens(DATA / "student_perplexity" / "tokens.csv")}
    common = sorted(set(exact) & set(student))
    if not common:
        return {}
    domain_means = []
    for di in range(len(DOMAINS)):
        vals = [student[p] - exact[p] for p in common if p // 512 == di]
        if vals:
            domain_means.append(float(np.mean(vals)))
    rng = np.random.default_rng(SEED)
    arr = np.array(domain_means, dtype=np.float64)
    boots = rng.choice(arr, size=(10000, len(arr)), replace=True).mean(axis=1)
    result = {
        "comparison": "student_joint_minus_exact_control_mean_domain_kld",
        "observed_mean_domain_difference": float(arr.mean()),
        "ci95_low": float(np.quantile(boots, 0.025)),
        "ci95_high": float(np.quantile(boots, 0.975)),
        "domains": len(arr),
        "bootstrap_samples": 10000,
        "method": "deterministic paired cluster bootstrap by whole domain chunk; wide because only seven independent chunks",
    }
    (OUT / "PAIRED_UNCERTAINTY.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hidden, moe = propagation_stats()
    router = router_stats()
    recovery = recovery_analysis()
    quality = quality_matrix()
    uncertainty = paired_quality_uncertainty()
    summary = {
        "hidden_rows": len(hidden), "moe_rows": len(moe), "router_rows": len(router),
        "recovery_rows": len(recovery), "quality_rows": len(quality), "paired_uncertainty": uncertainty,
        "key_files": {
            "hidden": str(OUT / "CONSECUTIVE_HIDDEN_PROPAGATION.csv"),
            "router": str(OUT / "CONSECUTIVE_ROUTER_CHANGES.csv"),
            "recovery": str(OUT / "PROGRESSIVE_RECOVERY.csv"),
            "quality": str(OUT / "QUALITY_MATRIX.csv"),
        },
    }
    (OUT / "CONSECUTIVE_ANALYSIS_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
