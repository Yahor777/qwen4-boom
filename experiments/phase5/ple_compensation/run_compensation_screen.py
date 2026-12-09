#!/usr/bin/env python3
"""Run bounded training-aware PLE compensation screen. CPU-only."""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import (
    CACHE,
    HIDDEN,
    LOCAL,
    REPO,
    RESULTS,
    REVISION,
    WIDTH,
    causal_depthwise_conv_batch,
    json_dump,
    load_ple_weights,
    ple_forward,
    rms_norm_group,
    scalar_rms_quantize_rows,
)
from qwen4boom.hf_stream import HfStreamingCheckpoint

HC = 4
RANK = 16
LORA_RANK = 4
EPOCHS = 150
LR = 0.01
WEIGHT_DECAY = 1e-4
RIDGE_LAMBDA = 1.0
TOTAL_ROWS = 160_003_584
BASE_HEADER_BYTES = 64
BUDGET_BYTES = 2_900_000_000


def relerr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(0, -2).norm(dim=-1) / (b.flatten(0, -2).norm(dim=-1) + 1e-20)


def bf16_round_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(torch.bfloat16).float()


def output_loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (out - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-20)


def quantized_embeddings(e_teacher: torch.Tensor, bits: int) -> torch.Tensor:
    sh = e_teacher.shape
    rows = e_teacher.reshape(-1, WIDTH).numpy()
    q = scalar_rms_quantize_rows(rows, bits)
    return torch.from_numpy(q.reshape(sh)).float()


def lowrank_correct(eq: torch.Tensor, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return eq + (eq @ v) @ u


def train_lowrank(eq: torch.Tensor, et: torch.Tensor, hidden_r: torch.Tensor, target_out: torch.Tensor, w: dict[str, torch.Tensor], objective: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    gen = torch.Generator().manual_seed(20261209)
    v = (torch.randn(HIDDEN, RANK, generator=gen) * 0.02).requires_grad_()
    u = torch.zeros(RANK, HIDDEN).requires_grad_()
    opt = torch.optim.Adam([v, u], lr=LR, weight_decay=WEIGHT_DECAY)
    hist = []
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        ec = lowrank_correct(eq, v, u)
        if objective == "row":
            loss = (ec - et).pow(2).mean() / et.pow(2).mean().clamp_min(1e-20)
        elif objective == "out":
            _, _, out = ple_forward(ec, hidden_r, w)
            loss = output_loss(out, target_out)
        else:
            raise ValueError(objective)
        loss.backward()
        opt.step()
        if epoch in (0, 1, 2, 10, 50, EPOCHS - 1):
            hist.append({"epoch": epoch, "loss": float(loss.detach())})
    return bf16_round_tensor(v), bf16_round_tensor(u), {"history": hist, "final_loss": float(loss.detach()), "deployment_dtype": "BF16", "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY}


def fit_dense_projections(eq: torch.Tensor, key_t: torch.Tensor, value_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    x = eq.reshape(-1, HIDDEN).double()
    yk = key_t.reshape(-1, 8192).double()
    yv = value_t.reshape(-1, HIDDEN).double()
    xtx = x.t() @ x
    reg = torch.eye(HIDDEN, dtype=torch.float64) * RIDGE_LAMBDA
    sol_k = torch.linalg.solve(xtx + reg, x.t() @ yk)
    sol_v = torch.linalg.solve(xtx + reg, x.t() @ yv)
    pred_k = x @ sol_k
    pred_v = x @ sol_v
    diag = {
        "ridge_lambda": RIDGE_LAMBDA,
        "key_train_relative_mse": float(((pred_k - yk).pow(2).mean() / yk.pow(2).mean()).item()),
        "value_train_relative_mse": float(((pred_v - yv).pow(2).mean() / yv.pow(2).mean()).item()),
    }
    return bf16_round_tensor(sol_k.t().float()), bf16_round_tensor(sol_v.t().float()), diag


def ple_forward_custom(emb: torch.Tensor, hidden_r: torch.Tensor, w: dict[str, torch.Tensor], key_proj: torch.Tensor | None = None, value_proj: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ww = dict(w)
    if key_proj is not None:
        ww["key_proj"] = key_proj
    if value_proj is not None:
        ww["value_proj"] = value_proj
    return ple_forward(emb, hidden_r, ww)


def lora_affine_forward(eq: torch.Tensor, hidden_r: torch.Tensor, w: dict[str, torch.Tensor], p: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = eq @ w["key_proj"].t() + (eq @ p["ak"]) @ p["bk"]
    value = eq @ w["value_proj"].t() + (eq @ p["av"]) @ p["bv"]
    key = key * p["key_scale"] + p["key_bias"]
    value = value * p["value_scale"] + p["value_bias"]
    key_normed = rms_norm_group(key, w["norm_key"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    query_normed = rms_norm_group(hidden_r, w["norm_query"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (HIDDEN ** 0.5)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(-2)
    flat = gated.flatten(-2)
    normed = rms_norm_group(flat, w["norm_conv"], HIDDEN)
    conv = causal_depthwise_conv_batch(normed, w["conv1d"], dilation=3, activation=True)
    return key, value, (flat + conv) * p["out_gain"]


def train_lora_affine(eq: torch.Tensor, hidden_r: torch.Tensor, target_out: torch.Tensor, w: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict]:
    gen = torch.Generator().manual_seed(20261210)
    p = {
        "ak": (torch.randn(HIDDEN, LORA_RANK, generator=gen) * 0.02).requires_grad_(),
        "bk": torch.zeros(LORA_RANK, 8192).requires_grad_(),
        "av": (torch.randn(HIDDEN, LORA_RANK, generator=gen) * 0.02).requires_grad_(),
        "bv": torch.zeros(LORA_RANK, HIDDEN).requires_grad_(),
        "key_scale": torch.ones(8192).requires_grad_(),
        "key_bias": torch.zeros(8192).requires_grad_(),
        "value_scale": torch.ones(HIDDEN).requires_grad_(),
        "value_bias": torch.zeros(HIDDEN).requires_grad_(),
        "out_gain": torch.ones(8192).requires_grad_(),
    }
    params = list(p.values())
    opt = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    hist = []
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        _, _, out = lora_affine_forward(eq, hidden_r, w, p)
        loss = output_loss(out, target_out)
        loss.backward()
        opt.step()
        if epoch in (0, 1, 2, 10, 50, EPOCHS - 1):
            hist.append({"epoch": epoch, "loss": float(loss.detach())})
    return {k: bf16_round_tensor(v) for k, v in p.items()}, {"history": hist, "final_loss": float(loss.detach()), "deployment_dtype": "BF16", "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY}


def summarize(vals: np.ndarray) -> dict[str, float | int]:
    if len(vals) == 0:
        return {"positions": 0, "mean": None, "median": None, "p90": None, "max": None}
    return {
        "positions": int(len(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
        "max": float(np.max(vals)),
    }


def method_bytes(method: str, bits: int) -> dict[str, int | float | bool | str]:
    """Physical accounting for the evaluated deployment representation.

    Key/value projection tensors already exist outside the compressed n-gram table. Dense retraining
    replaces them in-place and therefore has no incremental matrix-storage cost. Compact adapters are
    evaluated in explicitly stored BF16 adapter form; their optional foldable minimum is reported
    separately because linear factors can alternatively be merged into replacement projections.
    """
    base = TOTAL_ROWS * (2 + bits * WIDTH // 8) + BASE_HEADER_BYTES
    if method == "none":
        params = 0
        comp = 0
        foldable_min = 0
        invariant_projection_bytes = 0
    elif method == "proj_full_ls":
        params = 8192 * HIDDEN + HIDDEN * HIDDEN
        comp = 64
        foldable_min = 64
        invariant_projection_bytes = params * 2
    elif method in ("embed_lowrank16_row", "embed_lowrank16_out"):
        params = HIDDEN * RANK + RANK * HIDDEN
        comp = params * 2 + 64
        foldable_min = 64
        invariant_projection_bytes = (8192 * HIDDEN + HIDDEN * HIDDEN) * 2
    elif method == "lora4_affine":
        params = (HIDDEN * LORA_RANK + LORA_RANK * 8192) + (HIDDEN * LORA_RANK + LORA_RANK * HIDDEN) + 2 * 8192 + 2 * HIDDEN + 8192
        comp = params * 2 + 64
        nonfoldable_params = 8192 + HIDDEN + 8192
        foldable_min = nonfoldable_params * 2 + 64
        invariant_projection_bytes = (8192 * HIDDEN + HIDDEN * HIDDEN) * 2
    else:
        raise ValueError(method)
    total = base + comp
    total_foldable_min = base + foldable_min
    return {
        "base_ple_bytes": int(base),
        "compensation_bytes": int(comp),
        "total_bytes": int(total),
        "total_decimal_gb": float(total / 1e9),
        "bytes_per_row_effective": float(total / TOTAL_ROWS),
        "trainable_or_replacement_parameters": int(params),
        "foldable_min_compensation_bytes": int(foldable_min),
        "total_bytes_if_fully_folded": int(total_foldable_min),
        "invariant_projection_replacement_bytes": int(invariant_projection_bytes),
        "fits_2p9gb_evaluated_accounting": bool(total <= BUDGET_BYTES),
        "fits_2p9gb_fully_folded_accounting": bool(total_foldable_min <= BUDGET_BYTES),
        "storage_accounting_note": "projection tensors are invariant existing core weights; dense retraining replaces them, compact adapters are stored explicitly in BF16",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", default=str(LOCAL / "teacher_activations_s256_all.npz"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    if args.epochs != EPOCHS:
        raise SystemExit("epochs are fixed by PLAN.md; do not tune against validation")
    torch.set_grad_enabled(True)
    t0 = time.time()
    z = np.load(args.activations)
    manifest = json.loads((RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    meta = manifest["sequences_meta"]
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)

    domains = []
    splits = {"calibration": [], "validation": []}
    for m in meta:
        if m["domain"] not in domains:
            domains.append(m["domain"])
        prefix = f"s{m['index']}"
        item = {
            "domain": m["domain"],
            "tokens": z[f"{prefix}_tokens"],
            "rows": z[f"{prefix}_rows"],
            "embedding": torch.from_numpy(z[f"{prefix}_ple_embedding"]).float(),
            "hidden_r": torch.from_numpy(z[f"{prefix}_hidden_r"]).float(),
            "key": torch.from_numpy(z[f"{prefix}_key"]).float(),
            "value": torch.from_numpy(z[f"{prefix}_value"]).float(),
            "out": torch.from_numpy(z[f"{prefix}_ple_out"]).float(),
        }
        splits[m["split"]].append(item)
    packed = {}
    for split, arr in splits.items():
        arr = sorted(arr, key=lambda x: domains.index(x["domain"]))
        packed[split] = {
            "items": arr,
            "embedding": torch.stack([x["embedding"] for x in arr]),
            "hidden_r": torch.stack([x["hidden_r"] for x in arr]),
            "key": torch.stack([x["key"] for x in arr]),
            "value": torch.stack([x["value"] for x in arr]),
            "out": torch.stack([x["out"] for x in arr]),
        }
    print(json.dumps({"event": "loaded_activations", "domains": domains, "shape": list(packed["calibration"]["embedding"].shape)}), flush=True)

    all_results = []
    position_rows = []
    training_audit = {
        "evidence": "MEASURED(bounded local functional screen)",
        "seed": 20261209,
        "fixed_protocol": {"epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "ridge_lambda": RIDGE_LAMBDA},
        "validation_used_for_training_or_selection": False,
        "methods": {},
    }

    # Calibration/validation row-overlap strata use union across all domains.
    cal_rows_union = set()
    cal_counts = {}
    val_counts = {}
    val_rows_union = set()
    for item in packed["calibration"]["items"]:
        rows, counts = np.unique(item["rows"], return_counts=True)
        cal_rows_union.update(int(x) for x in rows)
        for r, c in zip(rows.tolist(), counts.tolist()):
            cal_counts[int(r)] = cal_counts.get(int(r), 0) + int(c)
    for item in packed["validation"]["items"]:
        rows, counts = np.unique(item["rows"], return_counts=True)
        val_rows_union.update(int(x) for x in rows)
        for r, c in zip(rows.tolist(), counts.tolist()):
            val_counts[int(r)] = val_counts.get(int(r), 0) + int(c)

    for bits in (1, 2):
        eq_packed = {}
        for split in ("calibration", "validation"):
            eq_packed[split] = quantized_embeddings(packed[split]["embedding"], bits)
        eq_cal = eq_packed["calibration"]
        et_cal = packed["calibration"]["embedding"]
        hr_cal = packed["calibration"]["hidden_r"]
        key_t_cal = packed["calibration"]["key"]
        value_t_cal = packed["calibration"]["value"]
        out_t_cal = packed["calibration"]["out"]

        methods = {}
        methods["none"] = {"kind": "none", "train": {"final_loss": None, "history": []}}
        wk_new, wv_new, dense_diag = fit_dense_projections(eq_cal, key_t_cal, value_t_cal)
        methods["proj_full_ls"] = {"kind": "dense", "key_proj": wk_new, "value_proj": wv_new, "train": dense_diag}
        print(json.dumps({"event": "trained", "bits": bits, "method": "proj_full_ls", **dense_diag}), flush=True)

        v_row, u_row, tr_row = train_lowrank(eq_cal, et_cal, hr_cal, out_t_cal, w, "row")
        methods["embed_lowrank16_row"] = {"kind": "lowrank", "v": v_row, "u": u_row, "train": tr_row}
        print(json.dumps({"event": "trained", "bits": bits, "method": "embed_lowrank16_row", "final_loss": tr_row["final_loss"]}), flush=True)

        v_out, u_out, tr_out = train_lowrank(eq_cal, et_cal, hr_cal, out_t_cal, w, "out")
        methods["embed_lowrank16_out"] = {"kind": "lowrank", "v": v_out, "u": u_out, "train": tr_out}
        print(json.dumps({"event": "trained", "bits": bits, "method": "embed_lowrank16_out", "final_loss": tr_out["final_loss"]}), flush=True)

        lora_p, tr_lora = train_lora_affine(eq_cal, hr_cal, out_t_cal, w)
        methods["lora4_affine"] = {"kind": "lora", "params": lora_p, "train": tr_lora}
        print(json.dumps({"event": "trained", "bits": bits, "method": "lora4_affine", "final_loss": tr_lora["final_loss"]}), flush=True)

        for method, rec in methods.items():
            training_audit["methods"][f"scalar{bits}_{method}"] = {
                **method_bytes(method, bits),
                "training": rec["train"],
            }
            for split in ("calibration", "validation"):
                eq = eq_packed[split]
                et = packed[split]["embedding"]
                hr = packed[split]["hidden_r"]
                kt = packed[split]["key"]
                vt = packed[split]["value"]
                ot = packed[split]["out"]
                with torch.no_grad():
                    if rec["kind"] == "none":
                        ec = eq
                        kq, vq, oq = ple_forward(eq, hr, w)
                    elif rec["kind"] == "dense":
                        ec = eq
                        kq, vq, oq = ple_forward_custom(eq, hr, w, rec["key_proj"], rec["value_proj"])
                    elif rec["kind"] == "lowrank":
                        ec = lowrank_correct(eq, rec["v"], rec["u"])
                        kq, vq, oq = ple_forward(ec, hr, w)
                    elif rec["kind"] == "lora":
                        ec = eq
                        kq, vq, oq = lora_affine_forward(eq, hr, w, rec["params"])
                    else:
                        raise ValueError(rec["kind"])
                    errs = {
                        "embedding": relerr(ec, et).reshape(len(domains), -1).numpy(),
                        "key_projection": relerr(kq, kt).reshape(len(domains), -1).numpy(),
                        "value_projection": relerr(vq, vt).reshape(len(domains), -1).numpy(),
                        "ple_output": relerr(oq, ot).reshape(len(domains), -1).numpy(),
                    }
                for di, domain in enumerate(domains):
                    item = packed[split]["items"][di]
                    rows = item["rows"]
                    row_seen = np.isin(rows, list(cal_rows_union))
                    seen_frac = row_seen.reshape(len(rows), -1).mean(axis=1)
                    flat_rows = rows.reshape(-1)
                    singleton = np.array([val_counts.get(int(r), 0) == 1 for r in flat_rows]).reshape(len(rows), -1)
                    probe_singleton = np.array([(val_counts.get(int(r), 0) + cal_counts.get(int(r), 0)) == 1 for r in flat_rows]).reshape(len(rows), -1)
                    any_singleton = singleton.any(axis=1)
                    any_probe_singleton = probe_singleton.any(axis=1)
                    masks = {
                        "all": np.ones(len(rows), dtype=bool),
                        "all_seen_union": seen_frac == 1.0,
                        "any_unseen_union": seen_frac < 1.0,
                        "majority_unseen_union": seen_frac < 0.5,
                        "mostly_unseen_75pct": seen_frac <= 0.25,
                        "all_unseen_union": seen_frac == 0.0,
                        "any_validation_singleton": any_singleton,
                        "any_probe_singleton": any_probe_singleton,
                    }
                    for stratum, mask in masks.items():
                        for metric, arr in errs.items():
                            vals = arr[di][mask]
                            s = summarize(vals)
                            row = {
                                "bits": bits,
                                "method": method,
                                "split": split,
                                "domain": domain,
                                "stratum": stratum,
                                "metric": metric,
                                **s,
                                **method_bytes(method, bits),
                            }
                            all_results.append(row)
                    # Position-level rows only for PLE output error, compact raw evidence.
                    for pos in range(len(rows)):
                        position_rows.append({
                            "bits": bits,
                            "method": method,
                            "split": split,
                            "domain": domain,
                            "position": pos,
                            "seen_row_fraction_calibration_union": float(seen_frac[pos]),
                            "any_validation_singleton_row": bool(any_singleton[pos]),
                            "any_probe_singleton_row": bool(any_probe_singleton[pos]),
                            "embedding_rel_l2": float(errs["embedding"][di, pos]),
                            "key_projection_rel_l2": float(errs["key_projection"][di, pos]),
                            "value_projection_rel_l2": float(errs["value_projection"][di, pos]),
                            "ple_output_rel_l2": float(errs["ple_output"][di, pos]),
                        })

    RESULTS.mkdir(parents=True, exist_ok=True)
    domain_path = RESULTS / "DOMAIN_RESULTS.csv"
    with domain_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_results)
    pos_path = RESULTS / "POSITION_RESULTS.csv"
    with pos_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(position_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(position_rows)

    # Sensitivity analysis: projection Gram spectrum and alignment of quantization error.
    sens = {"evidence": "MEASURED(bounded projection metric)", "bits": {}}
    with torch.no_grad():
        pmat = torch.cat([w["key_proj"], w["value_proj"]], dim=0).float()
        gram = pmat.t() @ pmat
        evals, evecs = torch.linalg.eigh(gram)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        gram_np = gram.numpy()
        block_traces = [float(torch.trace(gram[i * 128:(i + 1) * 128, i * 128:(i + 1) * 128]) / torch.trace(gram)) for i in range(16)]
        sens["gram"] = {
            "top8_eigenvalues": [float(x) for x in evals[:8]],
            "trace": float(torch.trace(gram)),
            "top16_energy_fraction": float(evals[:16].sum() / evals.sum()),
            "top64_energy_fraction": float(evals[:64].sum() / evals.sum()),
            "top256_energy_fraction": float(evals[:256].sum() / evals.sum()),
            "head_block_trace_fractions": block_traces,
            "uniform_random_direction_baseline": {"top16": 16 / 2048, "top64": 64 / 2048, "top256": 256 / 2048},
        }
        for bits in (1, 2):
            eq = quantized_embeddings(packed["calibration"]["embedding"], bits)
            d = (eq - packed["calibration"]["embedding"]).reshape(-1, HIDDEN)
            frac = {}
            for r in (16, 64, 256):
                proj = d @ evecs[:, :r]
                val = float(proj.pow(2).sum() / d.pow(2).sum().clamp_min(1e-20))
                frac[f"top{r}_error_energy_fraction"] = val
                frac[f"top{r}_enrichment_over_random_directions"] = val / (r / 2048)
            db = d.reshape(-1, 16, 128)
            eb = db.pow(2).sum(dim=(0, 2))
            frac["head_error_energy_fractions"] = [float(x) for x in (eb / eb.sum().clamp_min(1e-20))]
            sens["bits"][str(bits)] = frac

    json_dump(RESULTS / "SENSITIVITY_ANALYSIS.json", sens)
    training_audit["runtime"] = {"wall_time_s": time.time() - t0, "cuda_visible_devices": "", "peak_rss_bytes_linux_ru_maxrss": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
    training_audit["leakage_checks"] = {
        "validation_rows_used_in_fit": False,
        "fixed_epochs_not_validation_selected": True,
        "dense_projection_fit_input": "calibration only",
        "natural_row_overlap_measured_not_used_for_selection": True,
    }
    json_dump(RESULTS / "TRAINING_AUDIT.json", training_audit)
    print(json.dumps({"event": "screen_complete", "wall_time_s": time.time() - t0, "rows": len(all_results), "position_rows": len(position_rows)}), flush=True)


if __name__ == "__main__":
    main()
