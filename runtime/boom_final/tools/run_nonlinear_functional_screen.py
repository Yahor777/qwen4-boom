#!/usr/bin/env python3
"""Bounded nonlinear functional-compensation screen for Qwen4-Boom.

Uses only already committed compact capture artifacts.  The PLE split is
predeclared by independent document domain; the layer-10 MoE capture is a
contaminated diagnostic control and is never treated as final quality evidence.
"""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/boom_final/nonlinear_functional_screen_b65086"
PLE_PATH = ROOT / "results/phase9/causal_validation/compact_capture/ple_independent_compact_capture.npz"
MOE_PATH = ROOT / "results/phase9/causal_validation/compact_capture/layer10_expert_compact_capture.npz"
EXPECTED = {
    str(PLE_PATH): "338b6fdfcf3f14c1168b632d4221a87a142fd1b38bf9905140fb5c5eb67f1c55",
    str(MOE_PATH): "e045662a2c9514e592f64292a296ba3292775700674934030683178033fe0943",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resource_snapshot():
    snap = {}
    try:
        snap["nvidia_smi"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader"], text=True).strip()
    except Exception as e:
        snap["nvidia_smi"] = f"unavailable: {e}"
    try:
        with open("/proc/meminfo") as f:
            mem = {}
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers"):
                    mem[k] = int(v.strip().split()[0]) * 1024
        snap["meminfo_bytes"] = mem
    except Exception:
        pass
    try:
        st = os.statvfs(str(ROOT))
        snap["repo_disk_free_bytes"] = st.f_bavail * st.f_frsize
    except Exception:
        pass
    try:
        snap["loadavg"] = list(os.getloadavg())
    except Exception:
        pass
    return snap


def rel_err(pred, target):
    d = pred - target
    return float(np.mean(d * d) / np.mean(target * target))


def fit_ridge(x, y, alpha):
    x1 = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    a = x1.T @ x1 + alpha * np.eye(x1.shape[1], dtype=np.float32)
    b = x1.T @ y
    w = np.linalg.solve(a, b)
    return w


def eval_ridge(w, x):
    x1 = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    return x1 @ w


def torch():
    import torch as t
    return t


def train_lowrank_mlp(xtr, ytr, xva, yva, xte, yte, hidden, seed, max_epochs=1200, lr=3e-3, device="cuda"):
    """Train input-normalized tiny nonlinear residual adapter; validation-selected epoch only."""
    t = torch()
    t.manual_seed(seed)
    dev = device if device == "cuda" and t.cuda.is_available() else "cpu"
    x_mean = xtr.mean(axis=0, keepdims=True)
    x_std = xtr.std(axis=0, keepdims=True) + 1e-4

    def norm(x):
        return (x - x_mean) / x_std

    xt = t.tensor(norm(xtr), dtype=t.float32, device=dev)
    yt = t.tensor(ytr, dtype=t.float32, device=dev)
    xv = t.tensor(norm(xva), dtype=t.float32, device=dev)
    yv = t.tensor(yva, dtype=t.float32, device=dev)
    xs = t.tensor(norm(xte), dtype=t.float32, device=dev)
    ys = t.tensor(yte, dtype=t.float32, device=dev)
    din = xt.shape[1]
    dout = yt.shape[1]
    w1 = t.nn.Parameter(t.randn(din, hidden, device=dev) * (din ** -0.5))
    b1 = t.nn.Parameter(t.zeros(hidden, device=dev))
    w2 = t.nn.Parameter(t.zeros(hidden, dout, device=dev))
    b2 = t.nn.Parameter(t.zeros(dout, device=dev))
    params = [w1, b1, w2, b2]
    opt = t.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    best = {"val": float("inf"), "epoch": -1, "state": None}
    eval_every = 10
    for ep in range(max_epochs + 1):
        opt.zero_grad(set_to_none=True)
        h = t.tanh(xt @ w1 + b1)
        pred = h @ w2 + b2
        loss = t.mean((pred - yt) ** 2)
        loss.backward()
        opt.step()
        if ep % eval_every == 0 or ep == max_epochs:
            with t.no_grad():
                hv = t.tanh(xv @ w1 + b1)
                pv = hv @ w2 + b2
                vl = float(t.mean((pv - yv) ** 2).cpu())
            if vl < best["val"]:
                best["val"] = vl
                best["epoch"] = ep
                best["state"] = [p.detach().cpu().numpy().copy() for p in params]
    w1n, b1n, w2n, b2n = best["state"]

    def predict_np(x):
        xn = norm(x)
        with t.no_grad():
            xx = t.tensor(xn, dtype=t.float32, device=dev)
            pp = t.tanh(xx @ t.tensor(w1n, device=dev) + t.tensor(b1n, device=dev)) @ t.tensor(w2n, device=dev) + t.tensor(b2n, device=dev)
            return pp.cpu().numpy().astype(np.float32)

    result = {
        "hidden": hidden,
        "best_epoch": best["epoch"],
        "best_val_mse": best["val"],
        "parameter_count": int(w1n.size + b1n.size + w2n.size + b2n.size),
        "parameter_bytes_fp16": int(2 * (w1n.size + b1n.size + w2n.size + b2n.size)),
        "approx_active_flops_per_row": int(2 * (w1n.size + w2n.size)),
        "train_pred": predict_np(xtr),
        "val_pred": predict_np(xva),
        "test_pred": predict_np(xte),
        "device": dev,
        "x_mean": x_mean,
        "x_std": x_std,
        "weights": [w1n, b1n, w2n, b2n],
    }
    return result


def affine_calibration_controls(ybase, ytarget, tr, va, te):
    """Cheap calibration controls fitted on train rows only.

    These distinguish genuine input-dependent correction from simple scale/bias
    recalibration of the quantized output.
    """
    yt = ytarget[tr]
    yb = ybase[tr]
    eps = 1e-5
    global_scale = float(np.sum(yb * yt) / max(np.sum(yb * yb), eps))
    channel_scale = (np.sum(yb * yt, axis=0) / (np.sum(yb * yb, axis=0) + eps)).astype(np.float32)
    mean_residual = (yt - yb).mean(axis=0, keepdims=True).astype(np.float32)
    xm = yb.mean(axis=0, keepdims=True)
    ym = yt.mean(axis=0, keepdims=True)
    affine_scale = (((yb - xm) * (yt - ym)).mean(axis=0) / (((yb - xm) ** 2).mean(axis=0) + eps)).astype(np.float32)
    affine_bias = (ym - affine_scale * xm).astype(np.float32)

    def pred_global(x):
        return (global_scale - 1.0) * x

    def pred_channel(x):
        return (channel_scale - 1.0) * x

    def pred_mean(x):
        return np.repeat(mean_residual, x.shape[0], axis=0)

    def pred_affine(x):
        return (affine_scale - 1.0) * x + affine_bias

    return {
        "calibration_global_scale": {
            "train_pred": pred_global(ybase[tr]), "val_pred": pred_global(ybase[va]), "test_pred": pred_global(ybase[te]),
            "parameter_count": 1, "parameter_bytes_fp16": 2, "approx_active_flops_per_row": int(2 * ybase.shape[1]),
            "fitted_scale": global_scale,
        },
        "calibration_channel_scale": {
            "train_pred": pred_channel(ybase[tr]), "val_pred": pred_channel(ybase[va]), "test_pred": pred_channel(ybase[te]),
            "parameter_count": int(channel_scale.size), "parameter_bytes_fp16": int(2 * channel_scale.size),
            "approx_active_flops_per_row": int(2 * ybase.shape[1]),
        },
        "calibration_mean_residual": {
            "train_pred": pred_mean(ybase[tr]), "val_pred": pred_mean(ybase[va]), "test_pred": pred_mean(ybase[te]),
            "parameter_count": int(mean_residual.size), "parameter_bytes_fp16": int(2 * mean_residual.size),
            "approx_active_flops_per_row": int(ybase.shape[1]),
        },
        "calibration_channel_affine": {
            "train_pred": pred_affine(ybase[tr]), "val_pred": pred_affine(ybase[va]), "test_pred": pred_affine(ybase[te]),
            "parameter_count": int(2 * channel_scale.size), "parameter_bytes_fp16": int(4 * channel_scale.size),
            "approx_active_flops_per_row": int(3 * ybase.shape[1]),
        },
    }


def summarize_predictions(ybase, ytarget, preds, names):
    rows = []
    base = np.zeros_like(ybase)
    for name, pred in [("zero_correction", base)] + list(zip(names, preds)):
        corrected = ybase + pred
        rows.append({
            "variant": name,
            "relative_output_mse": rel_err(corrected, ytarget),
            "residual_capture_ratio": float(1.0 - rel_err(corrected, ytarget) / max(rel_err(ybase, ytarget), 1e-12)),
            "mean_cosine_corrected_target": float(np.mean(np.sum(corrected * ytarget, axis=1) / (np.linalg.norm(corrected, axis=1) * np.linalg.norm(ytarget, axis=1) + 1e-9))),
        })
    return rows


def split_domain(domains, train_names, val_names, test_names):
    dom = np.array([str(x) for x in domains])
    return (
        np.isin(dom, list(train_names)),
        np.isin(dom, list(val_names)),
        np.isin(dom, list(test_names)),
    )


def run_ple_screen():
    z = np.load(PLE_PATH, allow_pickle=True)
    qemb = z["selected_scalar1_embedding_f16"].astype(np.float32)
    exact_emb = z["selected_exact_embedding_f16"].astype(np.float32)
    qv = z["selected_value_quantized_f16"].astype(np.float32)
    ev = z["selected_value_exact_f16"].astype(np.float32)
    dom_all = z["domain"]
    selected = z["selected_positions"].astype(np.int32)
    if len(dom_all) != len(z["all_positions"]):
        raise RuntimeError("PLE full domain array does not align with all_positions")
    dom = dom_all[selected]
    if len(dom) != len(qemb):
        raise RuntimeError("PLE selected domain array does not align with selected tensors")
    # Predeclared independent-document split. It is fixed before model inspection:
    # train english/python_code/math, validation russian/javascript, locked test json_tool/polish.
    tr, va, te = split_domain(dom, ("english", "python_code", "math"), ("russian", "javascript"), ("json_tool", "polish"))
    if not (tr.sum() and va.sum() and te.sum()):
        raise RuntimeError("predeclared PLE split is empty")

    ybase = qv
    ytarget = ev
    residual = ytarget - ybase
    x = np.concatenate([qemb, qv], axis=1).astype(np.float32)
    out = {"split": {
        "rule": "predeclared independent domain split: train english/python_code/math; validation russian/javascript; locked test json_tool/polish",
        "train_rows": int(tr.sum()), "validation_rows": int(va.sum()), "locked_test_rows": int(te.sum()),
        "train_domains": sorted(set(str(d) for d in dom[tr])),
        "validation_domains": sorted(set(str(d) for d in dom[va])),
        "locked_test_domains": sorted(set(str(d) for d in dom[te])),
    }}

    variants = affine_calibration_controls(ybase, ytarget, tr, va, te)
    for alpha in (10.0, 100.0, 1000.0):
        w = fit_ridge(x[tr], residual[tr], alpha)
        variants[f"linear_ridge_a{alpha:g}"] = {
            "train_pred": eval_ridge(w, x[tr]), "val_pred": eval_ridge(w, x[va]), "test_pred": eval_ridge(w, x[te]),
            "parameter_count": int(w.size), "parameter_bytes_fp16": int(2*w.size), "approx_active_flops_per_row": int(2*w.size),
        }
    for hidden in (4, 8, 16):
        variants[f"nonlinear_tanh_lowrank_h{hidden}"] = train_lowrank_mlp(
            x[tr], residual[tr], x[va], residual[va], x[te], residual[te], hidden=hidden, seed=1234 + hidden)

    # Negative control: shuffled residual rows destroy the causal x->residual relation.
    rng = np.random.default_rng(991)
    perm = rng.permutation(tr.sum())
    shuffled_target = residual[tr].copy()[perm]
    variants["negative_shuffled_target_h8"] = train_lowrank_mlp(
        x[tr], shuffled_target, x[va], residual[va], x[te], residual[te], hidden=8, seed=991)

    # Oracle-only diagnostic: exact embedding is not deployable, so this is an upper-bound style control.
    x_oracle = np.concatenate([exact_emb, qv], axis=1).astype(np.float32)
    variants["oracle_exact_embedding_h8_not_deployable"] = train_lowrank_mlp(
        x_oracle[tr], residual[tr], x_oracle[va], residual[va], x_oracle[te], residual[te], hidden=8, seed=777)

    summary = {"train": {}, "validation": {}, "locked_test": {}}
    params = {}
    for name, v in variants.items():
        params[name] = {k: v[k] for k in ("parameter_count", "parameter_bytes_fp16", "approx_active_flops_per_row") if k in v}
        for split, mask, key in (("train", tr, "train_pred"), ("validation", va, "val_pred"), ("locked_test", te, "test_pred")):
            summary[split].update({r["variant"]: r for r in summarize_predictions(ybase[mask], ytarget[mask], [v[key]], [name])})

    best_val = min((v["best_val_mse"], n) for n, v in variants.items() if n.startswith("nonlinear"))[1]
    locked = summary["locked_test"]
    out.update({
        "target": "PLE value vector exact-vs-scalar1 quantized functional residual",
        "input": "deployable scalar1 embedding plus quantized value; exact-embedding variant is oracle-only",
        "baseline_locked_test": locked["zero_correction"],
        "parameter_ledgers": params,
        "metrics": summary,
        "validation_selected_nonlinear_variant": best_val,
        "negative_control_interpretation": "shuffled-target must not beat zero correction on locked test; calibration controls separate simple scale/bias correction from input-dependent adaptation",
        "preliminary_interpretation_rule": "input-dependent adaptation is interesting only if it materially beats the best cheap calibration control at matched or lower byte cost",
    })
    return out, variants, {
        "qemb": qemb, "exact_emb": exact_emb, "qv": qv, "exact_v": ev, "domain": np.array([str(d) for d in dom], dtype=object),
        "train_mask": tr, "validation_mask": va, "test_mask": te,
    }


def run_moe_diagnostic():
    z = np.load(MOE_PATH, allow_pickle=True)
    xin = z["hidden_inputs_to_routed_experts_f16"].astype(np.float32)
    ybase = z["native_iq3_mixture_output_f16"].astype(np.float32)
    ytarget = z["bf16_mixture_output_f16"].astype(np.float32)
    seq = z["sequence_id"].astype(np.int32)
    dom = z["domain"]
    residual = ytarget - ybase
    # Diagnostic-only split by capture chunk: train seq0/1/2, validation seq3, locked seq4.
    # The source audit already warns that expert-corpus chunks are not valid independent documents.
    tr = np.isin(seq, [0, 1, 2])
    va = seq == 3
    te = seq == 4
    x = np.concatenate([xin, ybase], axis=1).astype(np.float32)
    variants = affine_calibration_controls(ybase, ytarget, tr, va, te)
    for alpha in (100.0, 1000.0):
        w = fit_ridge(x[tr], residual[tr], alpha)
        variants[f"linear_ridge_a{alpha:g}"] = {
            "train_pred": eval_ridge(w, x[tr]), "val_pred": eval_ridge(w, x[va]), "test_pred": eval_ridge(w, x[te]),
            "parameter_count": int(w.size), "parameter_bytes_fp16": int(2*w.size), "approx_active_flops_per_row": int(2*w.size),
        }
    for hidden in (4, 8):
        variants[f"nonlinear_tanh_lowrank_h{hidden}"] = train_lowrank_mlp(
            x[tr], residual[tr], x[va], residual[va], x[te], residual[te], hidden=hidden, seed=2000 + hidden)
    rng = np.random.default_rng(992)
    shuffled_target = residual[tr].copy()[rng.permutation(tr.sum())]
    variants["negative_shuffled_target_h8"] = train_lowrank_mlp(
        x[tr], shuffled_target, x[va], residual[va], x[te], residual[te], hidden=8, seed=992)

    summary = {"train": {}, "validation": {}, "diagnostic_locked_seq": {}}
    params = {}
    masks = {"train": tr, "validation": va, "diagnostic_locked_seq": te}
    keys = {"train": "train_pred", "validation": "val_pred", "diagnostic_locked_seq": "test_pred"}
    for name, v in variants.items():
        params[name] = {k: v[k] for k in ("parameter_count", "parameter_bytes_fp16", "approx_active_flops_per_row") if k in v}
        for split in summary:
            mask = masks[split]
            summary[split].update({r["variant"]: r for r in summarize_predictions(ybase[mask], ytarget[mask], [v[keys[split]]], [name])})
    return {
        "target": "layer10 routed-MoE BF16-vs-native-IQ3 mixture residual prerequisite diagnostic",
        "validity": "DIAGNOSTIC_ONLY: source audit states expert corpus chunks are not valid independent documents; do not use as heldout quality proof",
        "split": {"train_sequences": [0, 1, 2], "validation_sequence": 3, "diagnostic_locked_sequence": 4,
                  "train_rows": int(tr.sum()), "validation_rows": int(va.sum()), "locked_rows": int(te.sum()),
                  "locked_domains": sorted(set(str(d) for d in dom[te]))},
        "baseline_diagnostic_locked": summary["diagnostic_locked_seq"]["zero_correction"],
        "parameter_ledgers": params,
        "metrics": summary,
        "existing_downstream_reference": {
            "mean_native_qmoe_kl_rows": float(np.mean(z["qmoe_per_token_kl"])),
            "mean_bf16_replacement_kl_rows": float(np.mean(z["bf16_replacement_per_token_kl"])),
            "note": "these are captured endpoint references only; the newly trained correctors were not downstream-injected",
        },
    }, variants


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {p: sha256_file(p) for p in EXPECTED}
    hash_status = {p: {"sha256": hashes[p], "expected": EXPECTED[p], "match": hashes[p] == EXPECTED[p]} for p in EXPECTED}
    if not all(v["match"] for v in hash_status.values()):
        raise RuntimeError("capture hash mismatch; refusing to run on unverified inputs")

    ple, ple_variants, ple_data = run_ple_screen()
    moe, moe_variants = run_moe_diagnostic()

    def strip_variant(v):
        return {k: (x.tolist() if isinstance(x, np.ndarray) and x.size < 20 else None if isinstance(x, np.ndarray) else x)
                for k, x in v.items() if k not in ("train_pred", "val_pred", "test_pred", "weights", "x_mean", "x_std")}

    result = {
        "schema": "qwen4boom.nonlinear-functional-screen.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "MEASURED_OFFLINE_SCREEN_NOT_DOWNSTREAM_NOT_FINAL",
        "coordinator_session": "devin-b65086b29bd3431281d9f0fe5306f031",
        "input_hashes": hash_status,
        "resource_snapshot_start": resource_snapshot(),
        "ple_independent_screen": ple,
        "moe_contaminated_prerequisite_diagnostic": moe,
        "cross_layer_asset_audit": {
            "artifact": "results/phase9/expert_subspaces/POSITION_ALIGNED_RESIDUALS.npz",
            "finding": "no shared (expert, token_row) key appears in more than one sampled layer, so this asset cannot train or test cross-layer compensation",
            "consequence": "cross-layer student-state capture remains a required new measurement; this screen does not claim cross-layer downstream evidence",
        },
        "boundary": "offline vector-space screen only. PLE uses independent document splits but f16 analysis copies; MoE uses a context-contaminated diagnostic corpus. No corrected candidate was injected into the model and no downstream logits/PPL/KLD improvement is claimed.",
        "wall_seconds": None,
    }
    result["wall_seconds"] = time.time() - t0
    result["resource_snapshot_end"] = resource_snapshot()

    json_path = OUT / "NONLINEAR_FUNCTIONAL_SCREEN.json"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    (OUT / "NONLINEAR_FUNCTIONAL_SCREEN.sha256").write_text(hashlib.sha256(json_path.read_bytes()).hexdigest() + "  " + json_path.name + "\n")

    # Save compact adapter payloads for reproducibility; source capture tensors are
    # not duplicated because their exact hashes are already recorded above.
    adapter_arrays = {
        "domain": ple_data["domain"], "train_mask": ple_data["train_mask"],
        "validation_mask": ple_data["validation_mask"], "test_mask": ple_data["test_mask"],
    }
    for name, variant in ple_variants.items():
        if "weights" in variant:
            for wi, arr in enumerate(variant["weights"]):
                adapter_arrays[f"{name}__w{wi}"] = arr
            adapter_arrays[f"{name}__x_mean"] = variant["x_mean"]
            adapter_arrays[f"{name}__x_std"] = variant["x_std"]
    np.savez_compressed(OUT / "PLE_ADAPTER_SCREEN_ARTIFACTS.npz", **adapter_arrays)
    print(json.dumps({
        "json": str(json_path),
        "ple_locked_zero": ple["baseline_locked_test"],
        "ple_locked_variants": ple["metrics"]["locked_test"],
        "moe_diag_zero": moe["baseline_diagnostic_locked"],
        "moe_diag_variants": moe["metrics"]["diagnostic_locked_seq"],
        "wall_seconds": result["wall_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
