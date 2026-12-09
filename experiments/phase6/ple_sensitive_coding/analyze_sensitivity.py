#!/usr/bin/env python3
"""Projection Gram, within/cross-head sensitivity and oracle analysis for Phase 6."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import CACHE, LOCAL, REPO, RESULTS as P5_RESULTS, REVISION, WIDTH, load_ple_weights, ple_forward, scalar_rms_quantize_rows
from phase6_common import EMBED, HEADS, RESULTS, head_rows, load_random_rows
from qwen4boom.hf_stream import HfStreamingCheckpoint

KS = [1, 2, 4, 8, 16, 32, 64, 128]


def eigendecompose_sym(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(g.astype(np.float64))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def main() -> None:
    torch.set_grad_enabled(False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    key = w["key_proj"].float().numpy()
    value = w["value_proj"].float().numpy()
    p = np.concatenate([key, value], axis=0)
    g64 = (p.T @ p).astype(np.float64)
    gk64 = (key.T @ key).astype(np.float64)
    gv64 = (value.T @ value).astype(np.float64)
    vals, vecs = eigendecompose_sym(g64)

    blocks = []
    fro2_total = float(np.sum(g64 * g64))
    fro2_diag = 0.0
    head_eigs = []
    for h in range(HEADS):
        sl = slice(h * WIDTH, (h + 1) * WIDTH)
        gh = g64[sl, sl]
        fro2_diag += float(np.sum(gh * gh))
        hv, _hu = eigendecompose_sym(gh)
        head_eigs.append(hv)
        hkv, _ = eigendecompose_sym(gk64[sl, sl])
        hvv, _ = eigendecompose_sym(gv64[sl, sl])
        blocks.append({
            "head": h,
            "trace": float(np.trace(gh)),
            "top1_eigenvalue": float(hv[0]),
            "top16_eigenvalue_fraction": float(hv[:16].sum() / hv.sum()),
            "key_trace": float(np.trace(gk64[sl, sl])),
            "value_trace": float(np.trace(gv64[sl, sl])),
        })

    # Head concentration of global eigenvectors: if global sensitive directions mix many heads,
    # independent per-head transforms cannot represent them exactly.
    concentration = []
    for k in (1, 4, 16, 64):
        v = vecs[:, :k].T.copy().reshape(k, HEADS, WIDTH)
        frac = (v * v).sum(axis=2)
        concentration.append({
            "topk": k,
            "mean_max_head_energy_fraction": float(frac.max(axis=1).mean()),
            "mean_max_head_enrichment_over_uniform": float(frac.max(axis=1).mean() / (1.0 / HEADS)),
            "min_max_head_energy_fraction": float(frac.max(axis=1).min()),
            "mean_top2_head_energy_fraction": float(np.sort(frac, axis=1)[:, -2:].sum(axis=1).mean()),
        })

    ids, rows = load_random_rows()
    per_head_rows = head_rows(rows)
    oracle_rows = []
    per_head_oracle_summary = {}
    for bits in (1, 2):
        head_summaries = []
        for h, xr in enumerate(per_head_rows):
            xq = scalar_rms_quantize_rows(xr, bits)
            err = (xq - xr).astype(np.float64)
            sl = slice(h * WIDTH, (h + 1) * WIDTH)
            gh = g64[sl, sl]
            hv, hu = eigendecompose_sym(gh)
            z = err @ hu
            weighted = (z * z) * hv[None, :]
            denom = weighted.sum(axis=1) + 1e-30
            for k in KS:
                frac = weighted[:, :k].sum(axis=1) / denom
                oracle_rows.append({
                    "bits": bits,
                    "head": h,
                    "topk": k,
                    "mean_error_energy_fraction_removed": float(frac.mean()),
                    "p50": float(np.median(frac)),
                    "p90": float(np.percentile(frac, 90)),
                    "uniform_random_direction_baseline": float(k / WIDTH),
                })
            head_summaries.append({
                "head": h,
                "top16": float((weighted[:, :16].sum(axis=1) / denom).mean()),
                "total_weighted_error": float(denom.mean()),
            })
        per_head_oracle_summary[str(bits)] = head_summaries

    # Calibration functional gain: compare predicted linear projection error energy with
    # measured nonlinear gated output error on real teacher positions.
    zact = np.load(LOCAL / "teacher_activations_s256_all.npz")
    manifest = json.loads((P5_RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    items = []
    for m in manifest["sequences_meta"]:
        if m["split"] != "calibration":
            continue
        pfx = f"s{m['index']}"
        items.append((m["domain"], torch.from_numpy(zact[f"{pfx}_ple_embedding"]).float(), torch.from_numpy(zact[f"{pfx}_hidden_r"]).float(), torch.from_numpy(zact[f"{pfx}_ple_out"]).float()))
    emb = torch.stack([x[1] for x in items])
    hidden = torch.stack([x[2] for x in items])
    target = torch.stack([x[3] for x in items])
    functional = {}
    for bits in (1, 2):
        sh = emb.shape
        eq = torch.from_numpy(scalar_rms_quantize_rows(emb.reshape(-1, WIDTH).numpy(), bits).reshape(sh)).float()
        _, _, out = ple_forward(eq, hidden, w)
        e = (eq - emb).reshape(-1, EMBED).double()
        gt = torch.tensor(g64, dtype=torch.float64)
        pred = ((e @ gt) * e).sum(dim=1).numpy()
        meas = ((out - target).reshape(-1, 8192).double() ** 2).sum(dim=1).numpy()
        mask = pred > 0
        lp = np.log(pred[mask])
        lm = np.log(meas[mask])
        ratio = meas[mask] / pred[mask]
        functional[str(bits)] = {
            "positions": int(mask.sum()),
            "pearson_log_predicted_vs_measured": float(pearsonr(lp, lm).statistic),
            "spearman_predicted_vs_measured": float(spearmanr(lp, lm).statistic),
            "effective_output_gain_over_projection_energy_mean": float(ratio.mean()),
            "effective_output_gain_over_projection_energy_p10": float(np.percentile(ratio, 10)),
            "effective_output_gain_over_projection_energy_p90": float(np.percentile(ratio, 90)),
            "prediction_note": "pred=e^T(P^T P)e for concatenated key/value projections; measured is nonlinear gated PLE output error on calibration positions",
        }

    top_energy = {str(k): float(vals[:k].sum() / vals.sum()) for k in (1, 4, 16, 64, 256)}
    out = {
        "evidence": "ANALYTICAL(projection Gram/block algebra) + MEASURED(random-row oracle errors and bounded calibration functional gain)",
        "projection_shapes": {"key": list(key.shape), "value": list(value.shape), "concatenated": list(p.shape)},
        "trace": {
            "combined": float(np.trace(g64)),
            "key": float(np.trace(gk64)),
            "value": float(np.trace(gv64)),
            "key_fraction": float(np.trace(gk64) / np.trace(g64)),
            "value_fraction": float(np.trace(gv64) / np.trace(g64)),
        },
        "global_spectrum": {
            "top1": float(vals[0]),
            "top16": float(vals[15]),
            "rank2048_uniform_baseline_top16": float(16 / EMBED),
            "energy_fraction_by_k": top_energy,
        },
        "cross_head": {
            "frobenius_squared_total": fro2_total,
            "frobenius_squared_within_head_blocks": fro2_diag,
            "within_head_frobenius_fraction": float(fro2_diag / fro2_total),
            "cross_head_frobenius_fraction": float(1.0 - fro2_diag / fro2_total),
            "within_head_frobenius_enrichment_over_uniform_blocks": float((fro2_diag / fro2_total) / (1.0 / HEADS)),
            "uniform_block_baseline": float(1.0 / HEADS),
            "global_eigenvector_head_concentration": concentration,
        },
        "within_head_blocks": blocks,
        "per_head_top16_eigenvalue_fraction_mean": float(np.mean([b["top16_eigenvalue_fraction"] for b in blocks])),
        "oracle_summary": per_head_oracle_summary,
        "functional_gain_calibration": functional,
        "random_row_sample": {"rows_per_head": len(per_head_rows[0]), "total_rows": len(rows), "seed": 20261210},
    }
    (RESULTS / "SENSITIVITY_ANALYSIS.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    with (RESULTS / "ORACLE_CURVES.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(oracle_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(oracle_rows)
    print(json.dumps({"event": "phase6_sensitivity_analysis", "oracle_rows": len(oracle_rows)}))


if __name__ == "__main__":
    main()
