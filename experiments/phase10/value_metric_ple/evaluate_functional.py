#!/usr/bin/env python3
"""Experiment 4: bounded full-PLE functional evaluation and PR34 independent diagnostics."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np  # noqa: E402
from phase9_common import HEADS, WIDTH, decomposed_ple_forward, load_teacher, load_weights, rel_l2  # noqa: E402
from runtime_reference import scalar_scale  # noqa: E402
from phase10_common import OUT, PR34_CAPTURE, collect_teacher_rows, gram_blocks, sha256_file, unpack_signs, value_metrics, write_csv  # noqa: E402
from run_binary_metric_optimization import exact_scale_index, nearest_log_scale  # noqa: E402

LAMBDA_KEYS = ("0.01", "0.03", "0.1")
PR34_CAPTURE_SHA256 = "338b6fdfcf3f14c1168b632d4221a87a142fd1b38bf9905140fb5c5eb67f1c55"


def decode_variant(codes: dict, name: str) -> np.ndarray:
    if name == "B2_euclidean_sign_scale_index":
        cb = codes["euclidean_scale_codebooks"]
        sc = np.zeros(len(codes["row_id"]), dtype=np.float64)
        for h in range(HEADS):
            m = codes["head"] == h
            sc[m] = cb[h][codes["euclidean_scale_index"][m]].astype(np.float64)
        return sc[:, None] * unpack_signs(codes["euclidean_signs_packed"])
    if name == "D_value_metric_cd_signs_continuous_scale":
        return codes["metric_continuous_scale"].astype(np.float64)[:, None] * unpack_signs(codes["metric_continuous_signs_packed"])
    if name == "E_value_metric_cd_signs_metric_scale_index":
        return codes["metric_discrete_scale"].astype(np.float64)[:, None] * unpack_signs(codes["metric_discrete_signs_packed"])
    if name == "E2_value_metric_cd_signs_phase9_scale_index":
        cbscale = np.zeros(len(codes["row_id"]), dtype=np.float64)
        cb = np.load(OUT / "METRIC_SCALE_CODEBOOKS.npz")["phase9_existing"]
        for h in range(HEADS):
            m = codes["head"] == h
            cbscale[m] = cb[h][codes["phase9cb_discrete_scale_index"][m]].astype(np.float64)
        return cbscale[:, None] * unpack_signs(codes["phase9cb_discrete_signs_packed"])
    if name.startswith("F_joint_value_key_lambda"):
        lam = name.split("lambda", 1)[1].replace("_continuous", "").replace("p", ".")
        key = f"joint_lambda_{lam.replace('.', 'p')}"
        return codes[f"{key}_scale"].astype(np.float64)[:, None] * unpack_signs(codes[f"{key}_signs_packed"])
    raise ValueError(name)



def decode_vector_variant(rows: dict, config: str) -> np.ndarray:
    z = np.load(OUT / "METRIC_VECTOR_CODEC_STATE.npz")
    if not (np.array_equal(z["row_id"], rows["ids"]) and np.array_equal(z["head"], rows["heads"])):
        raise ValueError("vector codec state row ordering mismatch")
    heads = z["head"]
    assignment = z[f"{config}_assignment"]
    shape_cbs = z[f"{config}_shape_codebooks"]
    scale_idx = z[f"{config}_scale_index"]
    scale_cbs = z[f"{config}_scale_codebooks"]
    nb = assignment.shape[1]
    block = WIDTH // nb
    shape = np.zeros((len(heads), WIDTH), dtype=np.float32)
    scale = np.zeros(len(heads), dtype=np.float32)
    for h in range(HEADS):
        m = heads == h
        for b in range(nb):
            sl = slice(b * block, (b + 1) * block)
            shape[m, sl] = shape_cbs[h, b][assignment[m, b]]
        scale[m] = scale_cbs[h][scale_idx[m]]
    return bf16_round_np(scale[:, None] * shape).astype(np.float64)


def joint_discrete_rows(lam: str) -> np.ndarray:
    z = np.load(OUT / "JOINT_DISCRETE_CODES.npz")
    return z[f"joint_lambda_{lam.replace('.', 'p')}_decoded_f32"].astype(np.float64)

def canonical_compact_lookup(rows: dict) -> np.ndarray:
    cb = np.load(OUT / "METRIC_SCALE_CODEBOOKS.npz")["phase9_existing"]
    x = rows["values"].astype(np.float64)
    out = np.zeros_like(x)
    centers = SCALAR_LLOYD_CENTERS[1]
    boundary = (centers[0] + centers[1]) / 2.0
    for h in range(HEADS):
        m = rows["heads"] == h
        sc = scalar_scale(x[m]).reshape(-1)
        _idx, cbsc = nearest_log_scale(sc, cb[h])
        bits = (x[m] / sc[:, None] >= boundary).astype(np.int64)
        out[m] = bf16_round_np(centers[bits].astype(np.float32) * cbsc[:, None].astype(np.float32))
    return out


def eval_embedding(qemb: torch.Tensor, exact: dict, hidden: torch.Tensor, w: dict) -> dict:
    q = decomposed_ple_forward(qemb, hidden, w)
    out = {
        "key_rel": rel_l2(q["key"], exact["key"]).numpy(),
        "key_cos": ((q["key_normed"] * exact["key_normed"]).sum(dim=-1) / ((torch.linalg.vector_norm(q["key_normed"], dim=-1) * torch.linalg.vector_norm(exact["key_normed"], dim=-1)) + 1e-12)).mean(dim=1).numpy(),
        "gate_abs": (q["gate"] - exact["gate"]).abs().reshape(q["gate"].shape[0], -1).mean(dim=1).numpy(),
        "gate_abs_p99_position": (q["gate"] - exact["gate"]).abs().reshape(q["gate"].shape[0], -1).quantile(0.99, dim=1).numpy(),
        "value_rel": rel_l2(q["value"], exact["value"]).numpy(),
        "value_cos": ((q["value"] * exact["value"]).sum(dim=-1) / ((torch.linalg.vector_norm(q["value"], dim=-1) * torch.linalg.vector_norm(exact["value"], dim=-1)) + 1e-12)).numpy(),
        "gated_rel": rel_l2(q["gated"], exact["gated"]).numpy(),
        "output_rel": rel_l2(q["out"], exact["out"]).numpy(),
    }
    return out


def summarize(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    rows = collect_teacher_rows()
    seqs = rows["sequences"]
    w = load_weights()
    zcodes = np.load(OUT / "BINARY_CODES.npz")
    codes = {k: zcodes[k] for k in zcodes.files}
    ids = rows["ids"]
    pos = rows["pos"]

    variants = {
        "A2_canonical_scalar1_phase9_scale_index": canonical_compact_lookup(rows),
        "B2_euclidean_sign_scale_index": decode_variant(codes, "B2_euclidean_sign_scale_index"),
        "D_value_metric_cd_signs_continuous_scale": decode_variant(codes, "D_value_metric_cd_signs_continuous_scale"),
        "E_value_metric_cd_signs_metric_scale_index": decode_variant(codes, "E_value_metric_cd_signs_metric_scale_index"),
        "E2_value_metric_cd_signs_phase9_scale_index": decode_variant(codes, "E2_value_metric_cd_signs_phase9_scale_index"),
    }
    for lam in LAMBDA_KEYS:
        tag = lam.replace('.', 'p')
        variants[f"F_joint_value_key_lambda{tag}_continuous"] = decode_variant(codes, f"F_joint_value_key_lambda{tag}_continuous")
        if (OUT / "JOINT_DISCRETE_CODES.npz").exists():
            variants[f"Fdiscrete_joint_value_key_lambda{tag}"] = joint_discrete_rows(lam)
    if (OUT / "METRIC_VECTOR_CODEC_STATE.npz").exists():
        variants["V_pvq_b8_k256_exact_fullgram_scale_index"] = decode_vector_variant(rows, "pvq_b8_k256_exact_fullgram")

    exact_cache = {}
    hidden_cache = {}
    masks = {}
    cal_union = set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())
    for s in seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        exact_cache[s["index"]] = decomposed_ple_forward(emb, hidden, w)
        hidden_cache[s["index"]] = hidden
        if s["split"] == "validation":
            seen_frac = np.mean([[int(r) in cal_union for r in rr] for rr in s["rows"]], axis=1)
            masks[s["index"]] = {
                "all": np.ones(256, dtype=bool),
                "majority_unseen": seen_frac < 0.5,
            }
        else:
            masks[s["index"]] = {"all": np.ones(256, dtype=bool), "majority_unseen": np.zeros(256, dtype=bool)}

    per_variant_seq = {}
    result_rows = []
    for name, qrows in variants.items():
        per_variant_seq[name] = {}
        for s in seqs:
            idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            qemb = torch.from_numpy(qrows[idx].reshape(256, HEADS * WIDTH).astype(np.float32))
            met = eval_embedding(qemb, exact_cache[s["index"]], hidden_cache[s["index"]], w)
            per_variant_seq[name][s["index"]] = met

    # Calibration-only lambda selection for F. Validation is never inspected for this choice.
    lam_scores = {}
    for lam in LAMBDA_KEYS:
        name = f"F_joint_value_key_lambda{lam.replace('.', 'p')}_continuous"
        vals = []
        for s in seqs:
            if s["split"] == "calibration":
                vals.extend(per_variant_seq[name][s["index"]]["output_rel"].tolist())
        lam_scores[lam] = float(np.mean(vals))
    best_lam = min(lam_scores, key=lam_scores.get)
    selected_f = f"F_joint_value_key_lambda{best_lam.replace('.', 'p')}_continuous"

    eval_variants = [n for n in variants if not n.startswith("F_joint") and not n.startswith("Fdiscrete_joint")] + ["F_selected_continuous", "F_selected_discrete"]
    if "F_selected_continuous" not in per_variant_seq:
        per_variant_seq["F_selected_continuous"] = per_variant_seq[selected_f]
    selected_fd = f"Fdiscrete_joint_value_key_lambda{best_lam.replace('.', 'p')}"
    if selected_fd in per_variant_seq and "F_selected_discrete" not in per_variant_seq:
        per_variant_seq["F_selected_discrete"] = per_variant_seq[selected_fd]

    for name in eval_variants:
        metric_names = ["value_rel", "value_cos", "key_rel", "key_cos", "gate_abs", "gated_rel", "output_rel"]
        for metric in metric_names:
            for split in ("calibration", "validation"):
                for domain in sorted({s["domain"] for s in seqs}) + ["all"]:
                    subset = [s for s in seqs if s["split"] == split and (domain == "all" or s["domain"] == domain)]
                    if not subset:
                        continue
                    for stratum in ("all", "majority_unseen"):
                        vals = []
                        for s in subset:
                            arr = per_variant_seq[name][s["index"]][metric]
                            vals.extend(arr[masks[s["index"]][stratum]].tolist())
                        if not vals:
                            continue
                        sm = summarize(vals)
                        result_rows.append({
                            "variant": name,
                            "selected_joint_lambda": best_lam if name in {"F_selected_continuous", "F_selected_discrete"} else None,
                            "metric": metric,
                            "split": split,
                            "domain": domain,
                            "stratum": stratum,
                            "positions": len(vals),
                            **sm,
                            "bytes_per_row": 17.0,
                            "evidence": "MEASURED bounded local PLE functional metrics; continuous-scale variants are diagnostic oracles, no downstream KLD claim",
                        })

    write_csv(OUT / "VALUE_FUNCTIONAL_PARETO.csv", result_rows)

    # PR34 compact independent diagnostic.  The capture is float16/reduced precision and lacks
    # query tensors, so this is a value-reconstruction diagnostic only, not full causal validation.
    pr34_rows = []
    pr34_trusted = PR34_CAPTURE.exists() and sha256_file(PR34_CAPTURE) == PR34_CAPTURE_SHA256
    if PR34_CAPTURE.exists() and not pr34_trusted:
        print({"event": "phase10_pr34_capture_rejected", "reason": "sha256 mismatch; pickle-capable capture not trusted"}, flush=True)
    pr34_report = OUT / "PR34_INDEPENDENT_DIAGNOSTICS.csv"
    if not pr34_trusted and pr34_report.exists():
        pr34_report.unlink()
    if pr34_trusted:
        # The object-dtype domain array requires pickle.  It is loaded only after pinning the exact
        # trusted PR34 artifact hash; a replaced/modified capture is rejected above.
        cap = np.load(PR34_CAPTURE, allow_pickle=True)
        exact_emb = cap["selected_exact_embedding_f16"].astype(np.float32)
        scalar_emb = cap["selected_scalar1_embedding_f16"].astype(np.float32)
        sel = cap["selected_positions"].astype(np.int64)
        row_ids = cap["ple_row_ids"][sel].astype(np.int64)
        domains = cap["domain"][sel].astype(str)
        grams = gram_blocks()
        # Re-encode the small capture rows from their own f16 values using the frozen metric codebook.
        cb = np.load(OUT / "METRIC_SCALE_CODEBOOKS.npz")["metric"]
        from run_binary_metric_optimization import deterministic_inits, optimize_discrete
        from explore_metric_vector_codebooks import exact_block_cd, exact_scale_index as vector_exact_scale_index, initial_assign, rms_scale
        cand = np.zeros_like(exact_emb, dtype=np.float64)
        candv = np.zeros_like(exact_emb, dtype=np.float64)
        vz = np.load(OUT / "METRIC_VECTOR_CODEC_STATE.npz")
        config = "pvq_b8_k256_exact_fullgram"
        shape_cbs = vz[f"{config}_shape_codebooks"]
        pvq_scale_cbs = vz[f"{config}_scale_codebooks"]
        # Encode per position/head independently. Repeated row ids retain one value in this capture
        # only approximately because f16 capture is already reduced precision; exact deployment would
        # use the table row once.  This is explicitly diagnostic.
        for h in range(HEADS):
            x = exact_emb[:, h * WIDTH:(h + 1) * WIDTH].astype(np.float64)
            ids_flat = row_ids[:, h]
            g = grams["value"][h]
            inits, _ = deterministic_inits(x, ids_flat, g)
            opt = optimize_discrete(x, g, cb[h], inits, rounds=2)
            q = opt["scale"][:, None] * opt["signs"]
            cand[:, h * WIDTH:(h + 1) * WIDTH] = q
            nb = shape_cbs.shape[1]
            block = WIDTH // nb
            sc0 = rms_scale(x)
            y = x / sc0[:, None]
            shape, assignment = initial_assign(y, shape_cbs[h].astype(np.float64), g, block)
            shape, assignment, _cd = exact_block_cd(y, shape_cbs[h].astype(np.float64), assignment, g, block, sweeps=2)
            _vidx, vsc = vector_exact_scale_index(x, shape, g, pvq_scale_cbs[h])
            qv = bf16_round_np((vsc[:, None] * shape).astype(np.float32)).astype(np.float64)
            candv[:, h * WIDTH:(h + 1) * WIDTH] = qv
        for h in range(HEADS):
            sl = slice(h * WIDTH, (h + 1) * WIDTH)
            vb = grams["value_proj"][:, sl]
            for domain in sorted(set(domains.tolist())) + ["all"]:
                m = np.array([d == domain or domain == "all" for d in domains])
                x = exact_emb[m, sl].astype(np.float64)
                qs = scalar_emb[m, sl].astype(np.float64)
                qc = cand[m, sl].astype(np.float64)
                vs = value_metrics(x, qs, vb)
                vc = value_metrics(x, qc, vb)
                vv = value_metrics(x, candv[m, sl].astype(np.float64), vb)
                pr34_rows.append({
                    "head": h,
                    "domain": domain,
                    "positions": int(np.sum(m)),
                    "scalar1_value_rel_mean": float(np.mean(vs["value_rel_l2"])),
                    "metric_binary_value_rel_mean": float(np.mean(vc["value_rel_l2"])),
                    "metric_pvq_b8_k256_value_rel_mean": float(np.mean(vv["value_rel_l2"])),
                    "relative_reduction_vs_scalar1": float(1.0 - np.mean(vc["value_rel_l2"]) / (np.mean(vs["value_rel_l2"]) + 1e-30)),
                    "pvq_relative_reduction_vs_scalar1": float(1.0 - np.mean(vv["value_rel_l2"]) / (np.mean(vs["value_rel_l2"]) + 1e-30)),
                    "evidence": "MEASURED PR34 compact capture diagnostic; source embedding reduced to float16 and query tensors missing",
                })
        write_csv(pr34_report, pr34_rows)

    print({"event": "phase10_functional_evaluation", "rows": len(result_rows), "best_lambda_calibration": best_lam, "lambda_scores": lam_scores, "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
