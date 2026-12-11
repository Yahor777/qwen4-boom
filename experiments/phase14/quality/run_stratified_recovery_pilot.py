#!/usr/bin/env python3
"""Bounded stratified recovery pilot on existing consecutive-layer captures.

This is a hidden/output-state regression pilot, not full-logit KD. It corrects the
Phase12 domain-confounded split by using interleaved validation positions within
every domain chunk, but it remains small and correlated because each domain chunk
is one document.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase14/quality"
DATA = Path("/home/ubuntu/data/phase12_quality")
WIDTH = 2048
NPOS = 3584
RANK = 16
EPOCHS = 200
LR = 0.03
SEED = 20261211
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]


def load_ids(path: Path) -> np.ndarray:
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_activation_dump(dump: Path, layer: int):
    chunks = []
    i = 0
    while (dump / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin").exists():
        chunks.append(load_ids(dump / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin"))
        i += 1
    if not chunks:
        raise RuntimeError(f"missing activation ids layer{layer} in {dump}")
    ids_raw = np.concatenate(chunks, axis=0)
    x_raw = np.array(np.memmap(dump / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    if len(x_raw) != len(ids_raw):
        raise RuntimeError(f"activation/id mismatch layer{layer}: {x_raw.shape} vs {ids_raw.shape}")
    raw_to_pos = []
    for file_idx, chunk_ids in enumerate(chunks):
        if len(chunk_ids) != 512:
            raise RuntimeError(f"expected one 512-row chunk per invocation, file{file_idx} has {len(chunk_ids)}")
        raw_to_pos.extend(range(file_idx * 512, (file_idx + 1) * 512))
    raw_to_pos = np.array(raw_to_pos, dtype=np.int64)
    x = np.empty_like(x_raw)
    ids = np.empty_like(ids_raw)
    x[raw_to_pos] = x_raw
    ids[raw_to_pos] = ids_raw
    return x, ids


def load_moe_capture(run_dir: Path, layer: int):
    return np.array(np.memmap(run_dir / "moe" / f"moe_out_layer{layer}.f32", dtype=np.float32, mode="r").reshape(NPOS, WIDTH))


def rel_rows(a, b):
    return np.linalg.norm(b - a, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-20)


def train_lowrank(x, target, train_pos, eval_pos, rank=RANK, epochs=EPOCHS, lr=LR):
    import torch
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    curve = []
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((u(v(xn)) - yn) ** 2)
        loss.backward()
        opt.step()
        if ep in (0, 9, 49, 99, epochs - 1):
            curve.append({"epoch": ep + 1, "train_mse_normalized": float(loss.detach().cpu())})
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    with torch.no_grad():
        xall = torch.tensor(x[eval_pos], dtype=torch.float32, device=dev)
        pred = (u(v((xall - xm) / xscale)) * yscale + ym).cpu().numpy().astype(np.float32)
    return pred, wall, dev.type, curve


def stratified_positions():
    all_pos = np.arange(NPOS, dtype=np.int64)
    validation = all_pos[(all_pos % 512) % 5 == 4]
    calibration = np.setdiff1d(all_pos, validation)
    subsets = {}
    for n in (1024, 2048, len(calibration)):
        # Evenly spaced ranks within every domain preserve domain proportions.
        chosen = []
        for d in range(7):
            cal_d = calibration[calibration // 512 == d]
            cnt = int(round(n * len(cal_d) / len(calibration)))
            if d == 6:
                cnt = n - len(chosen)
            idx = np.linspace(0, len(cal_d) - 1, num=max(cnt, 1), dtype=np.int64)
            chosen.extend(cal_d[idx].tolist())
        subsets[str(n)] = np.array(sorted(set(chosen)), dtype=np.int64)
    return calibration, validation, subsets


def main():
    xr, _idr = load_activation_dump(DATA / "reference_imatrix", 10)
    xs, _ids = load_activation_dump(DATA / "student_imatrix", 10)
    yr = load_moe_capture(DATA / "reference_perplexity", 10)
    ys = load_moe_capture(DATA / "student_perplexity", 10)
    codec_delta = np.array(np.memmap(DATA / "qmoe_replacement_delta_l10_phase8.f32", dtype=np.float32, mode="r").reshape(NPOS, WIDTH))
    calibration, validation, subsets = stratified_positions()
    variants = {
        "independent_layer_recovery_rank16": (xr, -codec_delta, yr + codec_delta),
        "progressive_student_state_recovery_rank16": (xs, yr - ys, ys),
    }
    rows = []
    total_wall = 0.0
    cuda_used = False
    curves = {}
    for variant, (x, target, endpoint_base) in variants.items():
        for n_s, train_pos in subsets.items():
            pred, wall, devtype, curve = train_lowrank(x, target, train_pos, validation)
            total_wall += wall
            cuda_used = cuda_used or devtype == "cuda"
            curves[f"{variant}_{n_s}"] = curve
            base_target = target[validation]
            base_rel = np.linalg.norm(base_target, axis=1) / np.maximum(np.linalg.norm(yr[validation], axis=1), 1e-20)
            after = target[validation] - pred
            after_rel = np.linalg.norm(after, axis=1) / np.maximum(np.linalg.norm(yr[validation], axis=1), 1e-20)
            endpoint_before = rel_rows(yr[validation], endpoint_base[validation])
            endpoint_after = rel_rows(yr[validation], endpoint_base[validation] + pred)
            rows.append({
                "variant": variant,
                "train_positions": int(len(train_pos)),
                "validation_positions": int(len(validation)),
                "target_fit_before_rel_l2": float(base_rel.mean()),
                "target_fit_after_rel_l2": float(after_rel.mean()),
                "target_fit_error_reduction": float(1.0 - after_rel.mean() / max(base_rel.mean(), 1e-20)),
                "endpoint_before_rel_l2": float(endpoint_before.mean()),
                "endpoint_after_rel_l2": float(endpoint_after.mean()),
                "endpoint_error_reduction": float(1.0 - endpoint_after.mean() / max(endpoint_before.mean(), 1e-20)),
                "rank": RANK,
                "epochs": EPOCHS,
                "adapter_bytes": int(2 * WIDTH * RANK * 4 + WIDTH * 4),
                "split": "validation every fifth local position within each domain; calibration remainder; nested size subsets preserve domain proportions",
                "evidence": "MEASURED bounded hidden/output-state regression pilot on controlled surrogate captures; not full-logit KD, not downstream runtime evidence",
            })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "TRAINING_CURVE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    by_variant = {}
    for row in rows:
        v = by_variant.setdefault(row["variant"], [])
        v.append(row)
    trends = {}
    for variant, vals in by_variant.items():
        vals = sorted(vals, key=lambda r: r["train_positions"])
        trends[variant] = {
            "sizes": [r["train_positions"] for r in vals],
            "endpoint_after_rel_l2": [r["endpoint_after_rel_l2"] for r in vals],
            "endpoint_error_reduction": [r["endpoint_error_reduction"] for r in vals],
            "positive_independent_trend": bool(vals[-1]["endpoint_error_reduction"] > 0.05 and vals[-1]["endpoint_error_reduction"] > vals[0]["endpoint_error_reduction"]),
        }
    summary = {
        "schema": "qwen4boom.phase14.recovery-pilot.v1",
        "positions_total": NPOS,
        "calibration_positions": int(len(calibration)),
        "validation_positions": int(len(validation)),
        "subsets": {k: int(len(v)) for k, v in subsets.items()},
        "gpu_train_wall_s": total_wall,
        "cuda_used": cuda_used,
        "trends": trends,
        "optimization_curves": curves,
        "limitations": [
            "hidden/output-state regression, not full-logit knowledge distillation",
            "only 3584 positions and seven document chunks; interleaved positions are correlated",
            "controlled IQ3/BF16-PLE surrogate, not original full BF16 teacher",
            "offline endpoint estimate, not integrated downstream runtime validation",
        ],
        "scale_decision": "do not scale to 128k/512k/2M on current evidence" if not any(t["positive_independent_trend"] for t in trends.values()) else "larger pilot may be justified",
    }
    (OUT / "KD_RECOVERY_PILOT.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "phase14_recovery_pilot", "wall_s": total_wall, "trends": trends}, indent=2))


if __name__ == "__main__":
    main()
