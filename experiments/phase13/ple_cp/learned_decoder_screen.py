#!/usr/bin/env python3
"""Calibration-only learned decoder/postprocessor screen for fixed CP trellis codes."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from phase13_common import HEADS, OUT, ROOT, WIDTH, json_dump, load_all, rel_l2_rows, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, expand_hyb_lut, load_hyb_lut, unpack_states_batch, unpack_scales_batch
from run_cp_pareto import evaluate_functional, exact_forward_cache


def fit_ridge_per_head(q: np.ndarray, x: np.ndarray, heads: np.ndarray, train_mask: np.ndarray, lam_rel: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    ws = np.zeros((HEADS, WIDTH, WIDTH), dtype=np.float32)
    bs = np.zeros((HEADS, WIDTH), dtype=np.float32)
    for h in range(HEADS):
        m = train_mask & (heads == h)
        xa = q[m].astype(np.float64)
        ya = x[m].astype(np.float64)
        xm = xa.mean(axis=0)
        ym = ya.mean(axis=0)
        xc = xa - xm
        yc = ya - ym
        xtx = xc.T @ xc
        lam = lam_rel * float(np.trace(xtx) / WIDTH)
        w = np.linalg.solve(xtx + lam * np.eye(WIDTH), xc.T @ yc)
        ws[h] = w.astype(np.float32)
        bs[h] = (ym - xm @ w).astype(np.float32)
    return ws, bs


def apply_ridge(q: np.ndarray, heads: np.ndarray, ws: np.ndarray, bs: np.ndarray) -> np.ndarray:
    out = np.empty_like(q)
    for h in range(HEADS):
        m = heads == h
        out[m] = q[m] @ ws[h] + bs[h]
    return out.astype(np.float32)


def refit_centers_coordinate(payload: np.ndarray, rows_x: np.ndarray, heads: np.ndarray, train_mask: np.ndarray, bits_per_value: float, centers0: np.ndarray) -> np.ndarray:
    """Closed-form minimum-coordinate-MSE centers for fixed codes/scales on calibration rows."""
    states = unpack_states_batch(payload, bits_per_value).astype(np.int64)
    scales = unpack_scales_batch(payload, bits_per_value, "log8").astype(np.float64)
    # Reproduce quantlut_sym mapping: first coordinate carries the sign flip.
    x = np.arange(1 << 16, dtype=np.uint32)
    hh = ((x + 1).astype(np.uint64) * x.astype(np.uint64)) & 0xFFFFFFFF
    sign = 1.0 - (((hh >> 15) & 1).astype(np.float64) * 2.0)
    idx = ((hh >> (16 - 9 - 1)) & ((1 << 9) - 1)).astype(np.int64)
    num = np.zeros_like(centers0, dtype=np.float64)
    den = np.zeros(len(centers0), dtype=np.float64)
    for i in np.where(train_mask)[0]:
        st = states[i]
        ci = idx[st]
        sg = sign[st]
        target = rows_x[i].astype(np.float64).reshape(-1, 2) / max(float(scales[i]), 1e-30)
        # target coordinate equals [sign*c0, c1].
        # Decoded coordinate error is scale * (center-target), so minimizing
        # original-row MSE weights every occurrence by scale^2.
        weight = float(scales[i]) ** 2
        np.add.at(num[:, 0], ci.reshape(-1), (weight * target[:, 0] * sg).reshape(-1))
        np.add.at(num[:, 1], ci.reshape(-1), (weight * target[:, 1]).reshape(-1))
        np.add.at(den, ci.reshape(-1), weight)
    centers = centers0.astype(np.float64).copy()
    nz = den > 0
    centers[nz, 0] = num[nz, 0] / den[nz]
    centers[nz, 1] = num[nz, 1] / den[nz]
    return centers.astype(np.float32)


def decode_with_centers(payload: np.ndarray, centers: np.ndarray, bits_per_value: float, scale_format: str) -> np.ndarray:
    lut = expand_hyb_lut(centers)
    states = unpack_states_batch(payload, bits_per_value).astype(np.int64)
    scales = unpack_scales_batch(payload, bits_per_value, scale_format).astype(np.float32)
    return (lut[states].reshape(len(states), WIDTH) * scales[:, None]).astype(np.float32)


class RowDenoiser(torch.nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.head = torch.nn.Embedding(HEADS, 8)
        self.net = torch.nn.Sequential(torch.nn.Linear(WIDTH + 8, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, WIDTH))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
            self.head.weight.zero_()

    def forward(self, x, h):
        return x + self.net(torch.cat([x, self.head(h)], dim=-1))


def train_denoiser(q: np.ndarray, x: np.ndarray, heads: np.ndarray, train_mask: np.ndarray, epochs: int = 80) -> tuple[RowDenoiser, dict]:
    torch.manual_seed(20261211)
    model = RowDenoiser().float()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    xx = torch.from_numpy(q[train_mask].astype(np.float32))
    yy = torch.from_numpy(x[train_mask].astype(np.float32))
    hh = torch.from_numpy(heads[train_mask].astype(np.int64))
    t0 = time.perf_counter()
    n = len(xx)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for st in range(0, n, 512):
            ix = perm[st:st + 512]
            pred = model(xx[ix], hh[ix])
            loss = torch.mean((pred - yy[ix]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(ix)
    return model.eval(), {"train_wall_time_s": time.perf_counter() - t0, "final_train_mse": float(loss), "epochs": epochs}


def apply_denoiser(model: RowDenoiser, q: np.ndarray, heads: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        xx = torch.from_numpy(q.astype(np.float32))
        hh = torch.from_numpy(heads.astype(np.int64))
        return torch.cat([model(xx[i:i + 8192], hh[i:i + 8192]) for i in range(0, len(xx), 8192)], dim=0).numpy().astype(np.float32)


def export_model_npz(model: RowDenoiser, path) -> None:
    sd = model.state_dict()
    arrays = {k.replace(".", "__"): v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}
    np.savez(path, **arrays)


def row_holdout_metrics(x: np.ndarray, q: np.ndarray, rows: dict) -> dict:
    rr = rel_l2_rows(x, q)
    train_row = rows["cal_counts"] > 0
    return {
        "row_rel_l2_mean": float(rr.mean()),
        "calibration_seen_row_rel_l2_mean": float(rr[train_row].mean()),
        "calibration_unseen_row_rel_l2_mean": float(rr[~train_row].mean()),
    }


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    centers0, _lut = load_hyb_lut()
    exact_cache = exact_forward_cache(seqs, weights)
    train_mask = rows["cal_counts"] > 0
    heads = rows["heads"].astype(np.int64)
    records = []
    audit = {"train_unique_rows": int(train_mask.sum()), "holdout_unique_rows": int((~train_mask).sum()), "method": "fixed trellis codes/scales; decoder/postprocessor fit only on rows with calibration occurrences"}

    for bpp in (1.0, 1.5, 2.0):
        base = np.load(OUT / f"cp{str(bpp).replace('.', 'p')}_bf16_payload.npy")
        payload = convert_bf16_cp_payload_to_log8(base, bpp)
        base_dec = decode_cp_rows_native(payload, _lut, bpp, "log8", ROOT)
        candidates = [("base", base_dec, 0, {})]

        centers_fit = refit_centers_coordinate(payload, rows["values"], heads, train_mask, bpp, centers0)
        cent_dec = decode_with_centers(payload, centers_fit, bpp, "log8")
        candidates.append(("refit_centers", cent_dec, 0, {}))

        ws, bs = fit_ridge_per_head(base_dec, rows["values"], heads, train_mask)
        ridge_dec = apply_ridge(base_dec, heads, ws, bs)
        ridge_bytes = HEADS * WIDTH * WIDTH * 2 + HEADS * WIDTH * 2
        candidates.append(("ridge_postprocess", ridge_dec, ridge_bytes, {}))

        cent_ridge_w, cent_ridge_b = fit_ridge_per_head(cent_dec, rows["values"], heads, train_mask)
        cent_ridge_dec = apply_ridge(cent_dec, heads, cent_ridge_w, cent_ridge_b)
        candidates.append(("refit_centers_plus_ridge", cent_ridge_dec, ridge_bytes, {}))

        torch.set_grad_enabled(True)
        model, train_info = train_denoiser(base_dec, rows["values"], heads, train_mask)
        torch.set_grad_enabled(False)
        mlp_dec = apply_denoiser(model, base_dec, heads)
        mlp_bytes = sum(p.numel() for p in model.parameters()) * 4
        export_model_npz(model, OUT / f"cp{str(bpp).replace('.', 'p')}_mlp_denoiser_weights.npz")
        candidates.append(("mlp_denoiser", mlp_dec, mlp_bytes, train_info))

        torch.set_grad_enabled(True)
        cent_model, cent_train_info = train_denoiser(cent_dec, rows["values"], heads, train_mask)
        torch.set_grad_enabled(False)
        cent_mlp_dec = apply_denoiser(cent_model, cent_dec, heads)
        export_model_npz(cent_model, OUT / f"cp{str(bpp).replace('.', 'p')}_refit_mlp_denoiser_weights.npz")
        candidates.append(("refit_centers_mlp_denoiser", cent_mlp_dec, mlp_bytes, cent_train_info))

        for suffix, dec, extra_bytes, extra in candidates:
            fm = evaluate_functional(dec, rows, seqs, weights, exact_cache)
            hm = row_holdout_metrics(rows["values"], dec, rows)
            name = f"cp{str(bpp).replace('.', 'p')}_log8_{suffix}"
            rec = {
                "candidate": name,
                "base_codec": f"cp{str(bpp).replace('.', 'p')}_log8",
                "extra_decoder_bytes": extra_bytes,
                **hm,
                **fm,
                **extra,
                "evidence": "MEASURED bounded exact-operator validation; decoder fit calibration rows/accesses only; downstream KLD/PPL NOT_MEASURED",
            }
            records.append(rec)
            print(json.dumps({"event": "phase13_learned_decoder", "candidate": name, "row": rec["row_rel_l2_mean"], "holdout": rec["calibration_unseen_row_rel_l2_mean"], "out": rec["validation_output_mean"]}, sort_keys=True))

    write_csv(OUT / "LEARNED_DECODER_PARETO.csv", records)
    json_dump(OUT / "LEARNED_DECODER_AUDIT.json", audit)
    print(json.dumps({"event": "phase13_learned_decoder_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
