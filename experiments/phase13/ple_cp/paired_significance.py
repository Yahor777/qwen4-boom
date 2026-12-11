#!/usr/bin/env python3
"""Paired bounded validation comparison of CP candidates against equal-byte PVQ controls."""
from __future__ import annotations

import math

import numpy as np
import torch

from phase13_common import OUT, ROOT, WIDTH, load_all, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, load_hyb_lut
from run_cp_pareto import compose_embedding, exact_forward_cache
from phase11_common import compare_forward, unseen_masks
from phase9_common import decomposed_ple_forward
from build_cp_artifacts import torch_mlp_apply

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase12" / "ple_quality"))
from ple_codecs import decode_rows as decode_control_rows, encode_rows as encode_control_rows  # noqa: E402


def functional_arrays(decoded: np.ndarray, rows: dict, seqs: list[dict], weights: dict, exact_cache: dict) -> dict:
    ids = rows["ids"]
    masks = unseen_masks(seqs)
    out = {}
    for s in seqs:
        if s["split"] != "validation":
            continue
        emb = torch.from_numpy(compose_embedding(decoded, ids, s["rows"]))
        hidden = torch.from_numpy(s["hidden"].astype(np.float32))
        q = decomposed_ple_forward(emb, hidden, weights)
        m = compare_forward(q, exact_cache[s["index"]])
        arr = np.asarray(m["output_rel"], dtype=np.float64)
        out[s["index"]] = {"domain": s["domain"], "all": arr, "majority_unseen": arr[masks[s["index"]]["majority"]]}
    return out


def doc_stats(diff_by_doc: dict) -> dict:
    vals = np.array([float(np.mean(x)) for x in diff_by_doc.values()], dtype=np.float64)
    n = len(vals)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    # t0.975,6 = 2.4469 for the seven bounded validation documents.
    tcrit = 2.4469 if n == 7 else 1.96
    half = tcrit * sd / math.sqrt(n) if n > 1 else 0.0
    return {"doc_mean_difference": mean, "doc_sd": sd, "doc_n": n, "doc_t95_halfwidth": half, "doc_t95_low": mean - half, "doc_t95_high": mean + half, "all_docs_negative": bool(np.all(vals < 0)), "doc_differences": vals.tolist()}


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    centers, lut = load_hyb_lut()
    exact_cache = exact_forward_cache(seqs, weights)
    decoded = {}

    for control in ("pvq17_m17", "pvq33_h33"):
        payload = encode_control_rows(control, rows["values"], rows["heads"], np.arange(len(rows["ids"]), dtype=np.int64))
        decoded[control] = decode_control_rows(control, payload, rows["heads"])

    for bpp, prefix in ((1.0, "cp1p0"), (1.5, "cp1p5"), (2.0, "cp2p0")):
        payload = convert_bf16_cp_payload_to_log8(np.load(OUT / f"{prefix}_bf16_payload.npy"), bpp)
        base = decode_cp_rows_native(payload, lut, bpp, "log8", ROOT)
        decoded[f"{prefix}_log8_base"] = base
        npz = OUT / f"{prefix}_mlp_denoiser_weights.npz"
        decoded[f"{prefix}_log8_mlp_denoiser"] = torch_mlp_apply(base, rows["heads"].astype(np.uint8), npz)

    z = np.load(OUT / "cp1p0_s3_scale_indices.npz")
    payload1 = convert_bf16_cp_payload_to_log8(np.load(OUT / "cp1p0_bf16_payload.npy"), 1.0)
    effective = payload1.copy()
    effective[:, -1] = z["centers_u8"][z["indices_u8"].astype(np.int64)]
    s3_base = decode_cp_rows_native(effective, lut, 1.0, "log8", ROOT)
    decoded["cp1p0_s3_mlp_denoiser"] = torch_mlp_apply(s3_base, rows["heads"].astype(np.uint8), OUT / "cp1p0_s3_mlp_denoiser_weights.npz")
    exception_dec = decoded["cp1p0_s3_mlp_denoiser"].copy()
    exception_mask = rows["cal_counts"] > 0
    exception_dec[exception_mask] = rows["values"][exception_mask]
    decoded["cp1p0_s3_mlp_exact_exceptions_allcal"] = exception_dec

    arrays = {name: functional_arrays(x, rows, seqs, weights, exact_cache) for name, x in decoded.items()}
    records = []
    comparisons = [
        ("cp1p0_log8_base", "pvq17_m17"),
        ("cp1p0_log8_mlp_denoiser", "pvq17_m17"),
        ("cp1p0_s3_mlp_denoiser", "pvq17_m17"),
        ("cp1p0_s3_mlp_exact_exceptions_allcal", "cp1p0_s3_mlp_denoiser"),
        ("cp2p0_log8_base", "pvq33_h33"),
        ("cp2p0_log8_mlp_denoiser", "pvq33_h33"),
    ]
    for cand, ctrl in comparisons:
        for subset in ("all", "majority_unseen"):
            diffs = {}
            cand_means = []
            ctrl_means = []
            for ix in arrays[cand]:
                a = arrays[cand][ix][subset]
                b = arrays[ctrl][ix][subset]
                diffs[ix] = a - b
                cand_means.append(float(np.mean(a)))
                ctrl_means.append(float(np.mean(b)))
            st = doc_stats(diffs)
            rec = {
                "candidate": cand,
                "control": ctrl,
                "subset": subset,
                "candidate_mean": float(np.mean(cand_means)),
                "control_mean": float(np.mean(ctrl_means)),
                "mean_difference_candidate_minus_control": st["doc_mean_difference"],
                "t95_low": st["doc_t95_low"],
                "t95_high": st["doc_t95_high"],
                "all_docs_negative": st["all_docs_negative"],
                "doc_n": st["doc_n"],
                "doc_differences_json": str(st["doc_differences"]),
                "evidence": "MEASURED paired bounded validation exact-operator output error; seven short documents only, so CIs are low-power and downstream KLD/PPL remain NOT_MEASURED",
            }
            records.append(rec)
            print({"candidate": cand, "control": ctrl, "subset": subset, "diff": rec["mean_difference_candidate_minus_control"], "ci": [rec["t95_low"], rec["t95_high"]]})
    write_csv(OUT / "CP_PAIRED_SIGNIFICANCE.csv", records)
    np.savez(OUT / "CP_FUNCTIONAL_ARRAYS.npz", **{f"{name}_seq{ix}_{subset}": arrays[name][ix][subset] for name in arrays for ix in arrays[name] for subset in ("all", "majority_unseen")})
    print({"event": "phase13_paired_significance_complete", "rows": len(records)})


if __name__ == "__main__":
    main()
