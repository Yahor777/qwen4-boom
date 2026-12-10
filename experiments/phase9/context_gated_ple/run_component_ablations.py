#!/usr/bin/env python3
"""Run causal K/V/gate/convolution component ablations on bounded real teacher activations."""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase9_common import (  # noqa: E402
    HC,
    HEADS,
    HIDDEN,
    OUT,
    WIDTH,
    decomposed_ple_forward,
    json_dump,
    load_teacher,
    load_weights,
    mixed_total_bytes,
    nominal_mixed_rows,
    pearson_np,
    quantized_embedding,
    rel_l2,
    row_stats,
    spearman_np,
)

REPRESENTATIONS = [
    "scalar1",
    "scalar2",
    "mixed7_random",
    "mixed7_combined",
    "mixed10_random",
    "mixed10_combined",
]
BYTES_PER_ROW = {
    "scalar1": 18.0,
    "scalar2": 34.0,
    "mixed7_random": mixed_total_bytes(nominal_mixed_rows(0.07)) / 160_003_584,
    "mixed7_combined": mixed_total_bytes(nominal_mixed_rows(0.07)) / 160_003_584,
    "mixed10_random": mixed_total_bytes(nominal_mixed_rows(0.10)) / 160_003_584,
    "mixed10_combined": mixed_total_bytes(nominal_mixed_rows(0.10)) / 160_003_584,
}


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if not len(a):
        return {"mean": None, "p90": None, "max": None, "positions": 0}
    return {"mean": float(np.mean(a)), "p90": float(np.percentile(a, 90)), "max": float(np.max(a)), "positions": int(len(a))}


def component_metrics(exact: dict, q: dict) -> dict:
    # key direction after RMS normalization, per hyper-connection stream.
    kn_e = exact["key_normed"]
    kn_q = q["key_normed"]
    cos = (kn_e * kn_q).sum(dim=-1) / ((torch.linalg.vector_norm(kn_e, dim=-1) * torch.linalg.vector_norm(kn_q, dim=-1)) + 1e-12)
    key_rel = rel_l2(q["key"], exact["key"])
    gate_abs = (q["gate"] - exact["gate"]).abs().reshape(-1)
    gate_pre_sign_change = ((q["gate_pre"] * exact["gate_pre"]) < 0).float().reshape(-1)
    vals = {
        "key_cos_mean": float(cos.mean()),
        "key_cos_p10": float(torch.quantile(cos.reshape(-1), 0.1)),
        "key_rel_mean": float(key_rel.mean()),
        "key_rel_p90": float(torch.quantile(key_rel, 0.9)),
        "gate_abs_mean": float(gate_abs.mean()),
        "gate_abs_p90": float(torch.quantile(gate_abs, 0.9)),
        "gate_abs_max": float(gate_abs.max()),
        "gate_sign_change_fraction": float(gate_pre_sign_change.mean()),
        "gate_saturation_exact_fraction": float(((exact["gate"] < 0.01) | (exact["gate"] > 0.99)).float().mean()),
        "gate_saturation_quant_fraction": float(((q["gate"] < 0.01) | (q["gate"] > 0.99)).float().mean()),
        "value_rel_mean": float(rel_l2(q["value"], exact["value"]).mean()),
        "preconv_rel_mean": float(rel_l2(q["gated"], exact["gated"]).mean()),
        "preconv_rel_p90": float(torch.quantile(rel_l2(q["gated"], exact["gated"]), 0.9)),
        "conv_rel_mean": float(rel_l2(q["conv"], exact["conv"]).mean()),
        "output_rel_mean": float(rel_l2(q["out"], exact["out"]).mean()),
        "output_rel_p90": float(torch.quantile(rel_l2(q["out"], exact["out"]), 0.9)),
        "output_rel_max": float(rel_l2(q["out"], exact["out"]).max()),
    }
    eg = exact["gate_pre"].reshape(-1).numpy()
    qg = q["gate_pre"].reshape(-1).numpy()
    vals["gate_pre_pearson"] = pearson_np(eg, qg)
    vals["gate_pre_spearman"] = spearman_np(eg, qg)
    k = max(1, int(round(0.1 * len(eg))))
    top_e = set(np.argsort(-np.abs(eg))[:k].tolist())
    top_q = set(np.argsort(-np.abs(qg))[:k].tolist())
    vals["gate_top10_abs_overlap"] = len(top_e & top_q) / k
    return vals


def per_position_metrics(exact: dict, q: dict) -> dict[str, np.ndarray]:
    return {
        "gate_abs": (q["gate"] - exact["gate"]).abs().reshape(q["gate"].shape[0], -1).mean(dim=1).numpy(),
        "value_rel": rel_l2(q["value"], exact["value"]).numpy(),
        "preconv_rel": rel_l2(q["gated"], exact["gated"]).numpy(),
        "conv_rel": rel_l2(q["conv"], exact["conv"]).numpy(),
        "output_rel": rel_l2(q["out"], exact["out"]).numpy(),
    }


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    _z, seqs = load_teacher()
    w = load_weights()
    stats = row_stats()

    pos_rows = []
    seq_rows = []
    gate_pred = []
    exact_cache = {}
    for s in seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        exact_cache[s["index"]] = decomposed_ple_forward(emb, hidden, w)

    # Exact linear per-head attribution for Scalar1 on validation rows.  This is exact for the
    # linear K/V projections, but intentionally not claimed as a nonlinear output decomposition.
    key_w = w["key_proj"].float().numpy()
    value_w = w["value_proj"].float().numpy()
    head_key_energy = np.zeros(HEADS, dtype=np.float64)
    head_value_energy = np.zeros(HEADS, dtype=np.float64)
    for s in seqs:
        if s["split"] != "validation":
            continue
        exact_rows = s["embedding"].reshape(-1, HEADS, WIDTH)
        q_rows = quantized_embedding(s, "scalar1", stats).reshape(-1, HEADS, WIDTH)
        d = q_rows - exact_rows
        for h in range(HEADS):
            sl = slice(h * WIDTH, (h + 1) * WIDTH)
            dh = d[:, h, :]
            head_key_energy[h] += float(np.sum((dh @ key_w[:, sl].T) ** 2))
            head_value_energy[h] += float(np.sum((dh @ value_w[:, sl].T) ** 2))
    head_rows = []
    for h in range(HEADS):
        head_rows.append({
            "representation": "scalar1",
            "component": "head_linear_attribution",
            "scope": "validation_all",
            "domain": "all",
            "split": "validation",
            "stratum": "all",
            "head": h,
            "head_kind": "bigram" if h < 8 else "trigram",
            "key_error_energy_share": float(head_key_energy[h] / head_key_energy.sum()),
            "value_error_energy_share": float(head_value_energy[h] / head_value_energy.sum()),
            "positions": sum(256 for s in seqs if s["split"] == "validation"),
        })

    # Static split/stratum provenance.  Validation occurrence is used only to define diagnostic
    # strata, never to fit any allocation or quantization parameter.
    cal_union = set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())
    val_counts = {}
    cal_counts_map = {}
    for s in seqs:
        target = val_counts if s["split"] == "validation" else cal_counts_map
        for r in s["rows"].reshape(-1):
            target[int(r)] = target.get(int(r), 0) + 1
    mask_cache = {}
    for s in seqs:
        masks = {"all": np.ones(256, dtype=bool)}
        if s["split"] == "validation":
            seen_frac = np.mean([[int(r) in cal_union for r in rows] for rows in s["rows"]], axis=1)
            probe_single = np.array([[((val_counts.get(int(r), 0) + cal_counts_map.get(int(r), 0)) == 1) for r in rows] for rows in s["rows"]]).any(axis=1)
            masks["majority_unseen_union"] = seen_frac < 0.5
            masks["mostly_unseen_75pct"] = seen_frac <= 0.25
            masks["any_probe_singleton"] = probe_single
        else:
            masks["majority_unseen_union"] = np.zeros(256, dtype=bool)
            masks["mostly_unseen_75pct"] = np.zeros(256, dtype=bool)
            masks["any_probe_singleton"] = np.zeros(256, dtype=bool)
        mask_cache[s["index"]] = masks

    for rep in REPRESENTATIONS:
        pos_metric_arrays = defaultdict(dict)
        seq_out_means = []
        component_out_means = defaultdict(list)
        aggregate_exact_gates = []
        aggregate_quant_gates = []
        aggregate_counts = []
        aggregate_query_norm = []
        for s in seqs:
            exact = exact_cache[s["index"]]
            qemb_np = quantized_embedding(s, rep, stats)
            qemb = torch.from_numpy(qemb_np)
            hidden = torch.from_numpy(s["hidden"])
            qfull = decomposed_ple_forward(qemb, hidden, w)
            # Component interventions.  Because V does not enter the gate, C is mathematically
            # identical output-wise to exact-gate+V-quantized oracle E; likewise B and F.
            key_q = qfull["key"]
            value_q = qfull["value"]
            exact_key = exact["key"]
            exact_value = exact["value"]
            exact_gate = exact["gate_pre"]
            variants = {
                "A_exactK_exactV": exact,
                "B_quantK_exactV": decomposed_ple_forward(qemb, hidden, w, key_input=key_q, value_input=exact_value),
                "C_exactK_quantV": decomposed_ple_forward(qemb, hidden, w, key_input=exact_key, value_input=value_q),
                "D_quantK_quantV": qfull,
                "G_D_no_conv": decomposed_ple_forward(qemb, hidden, w, key_input=key_q, value_input=value_q, conv_mode="none"),
            }
            # Oracle additive-convolution diagnostic: quantized direct gated value plus exact convolution.
            hvar = dict(variants["D_quantK_quantV"])
            hvar["conv"] = exact["conv"]
            hvar["out"] = hvar["gated"] + exact["conv"]
            variants["H_D_oracle_exact_conv"] = hvar
            # Copies make the logical E/F interventions explicit while preserving the alias warning.
            variants["E_exactgate_quantV_oracle"] = dict(variants["C_exactK_quantV"])
            variants["F_quantgate_exactV"] = dict(variants["B_quantK_exactV"])

            posidx = np.array([stats["pos"][int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            row_counts = stats["counts"][posidx].reshape(s["rows"].shape)
            mean_count = row_counts.mean(axis=1)
            aggregate_counts.append(mean_count)
            aggregate_exact_gates.append(np.abs(exact["gate_pre"].reshape(len(mean_count), HC).mean(dim=1).numpy()))
            aggregate_quant_gates.append(np.abs(qfull["gate_pre"].reshape(len(mean_count), HC).mean(dim=1).numpy()))
            aggregate_query_norm.append(torch.linalg.vector_norm(exact["query_normed"], dim=-1).mean(dim=1).numpy())

            for comp, qv in variants.items():
                met = component_metrics(exact, qv)
                ppm = per_position_metrics(exact, qv)
                for metric_name, arr in ppm.items():
                    pos_metric_arrays[(comp, metric_name)][s["index"]] = arr
                row = {
                    "representation": rep,
                    "component": comp,
                    "scope": "sequence",
                    "sequence": s["index"],
                    "domain": s["domain"],
                    "split": s["split"],
                    "stratum": "all",
                    "positions": 256,
                    "bytes_per_row": BYTES_PER_ROW[rep],
                    **met,
                }
                if comp.startswith("E_") or comp.startswith("F_"):
                    row["alias_note"] = "mathematically identical output to C/B because value does not enter gate; retained as explicitly named oracle intervention"
                seq_rows.append(row)
                component_out_means[comp].append(met["output_rel_mean"])
                if comp == "D_quantK_quantV":
                    seq_out_means.append((s, met["output_rel_mean"]))

        # Domain/rare/unseen aggregation from per-position arrays.
        strata = ["all", "majority_unseen_union", "mostly_unseen_75pct", "any_probe_singleton"]
        for (comp, metric_name), byseq in pos_metric_arrays.items():
            if metric_name not in ("output_rel", "preconv_rel", "conv_rel", "gate_abs", "value_rel"):
                continue
            for domain in sorted({s["domain"] for s in seqs}) + ["all"]:
                for split in ("calibration", "validation"):
                    seq_subset = [s for s in seqs if (domain == "all" or s["domain"] == domain) and s["split"] == split]
                    if not seq_subset:
                        continue
                    for stratum in strata:
                        chosen_np = []
                        for s in seq_subset:
                            arr = byseq[s["index"]]
                            mask = mask_cache[s["index"]][stratum]
                            chosen_np.append(arr[mask])
                        chosen = np.concatenate(chosen_np) if chosen_np else np.empty(0)
                        if len(chosen) or stratum == "all":
                            sm = summarize(chosen.tolist())
                            positions = sm.pop("positions")
                            seq_rows.append({
                                "representation": rep,
                                "component": comp,
                                "scope": "stratum_metric",
                                "metric": metric_name,
                                "domain": domain,
                                "split": split,
                                "stratum": stratum,
                                "positions": positions,
                                "mean": sm["mean"],
                                "p90": sm["p90"],
                                "max": sm["max"],
                                "bytes_per_row": BYTES_PER_ROW[rep],
                            })

        # Sequence-level bootstrap: one of the two chunks per domain, preserving equal domain weight.
        rng = np.random.default_rng(20261210)
        by_domain = defaultdict(list)
        for s, m in seq_out_means:
            by_domain[s["domain"]].append(m)
        domains = sorted(by_domain)
        boots = []
        for _ in range(5000):
            boots.append(float(np.mean([rng.choice(by_domain[d]) for d in domains])))
        # Gate predictability and count relation.
        eg = np.concatenate(aggregate_exact_gates)
        qg = np.concatenate(aggregate_quant_gates)
        mc = np.concatenate(aggregate_counts)
        qnorm = np.concatenate(aggregate_query_norm)
        gate_abs_d = np.concatenate([pos_metric_arrays[("D_quantK_quantV", "gate_abs")][s["index"]] for s in seqs])
        pre_d = pos_metric_arrays[("D_quantK_quantV", "preconv_rel")]
        conv_d = pos_metric_arrays[("D_quantK_quantV", "conv_rel")]
        temporal = {}
        for lag in (0, 3, 6, 9):
            xs = []
            ys = []
            for s in seqs:
                a = pre_d[s["index"]]
                b = conv_d[s["index"]]
                if lag == 0:
                    xs.append(a); ys.append(b)
                else:
                    xs.append(a[:-lag]); ys.append(b[lag:])
            temporal[f"temporal_lag{lag}_preconv_conv_pearson"] = pearson_np(np.concatenate(xs), np.concatenate(ys))
        pre_all = np.concatenate([pre_d[s["index"]] for s in seqs])
        conv_all = np.concatenate([conv_d[s["index"]] for s in seqs])
        k = max(1, int(round(0.1 * len(eg))))
        top_e = set(np.argsort(-eg)[:k].tolist())
        top_q = set(np.argsort(-qg)[:k].tolist())
        dmean = float(np.mean(component_out_means["D_quantK_quantV"]))
        bmean = float(np.mean(component_out_means["B_quantK_exactV"]))
        cmean = float(np.mean(component_out_means["C_exactK_quantV"]))
        gate_pred.append({
            "representation": rep,
            "positions": len(eg),
            "mean_abs_gate_exact": float(np.mean(eg)),
            "mean_abs_gate_quant": float(np.mean(qg)),
            "gate_pre_pearson_positions": pearson_np(eg, qg),
            "gate_pre_spearman_positions": spearman_np(eg, qg),
            "gate_top10_abs_overlap_positions": len(top_e & top_q) / k,
            "mean_position_count_pearson_with_exact_gate": pearson_np(mc, eg),
            "mean_position_count_spearman_with_exact_gate": spearman_np(mc, eg),
            "mean_position_count_spearman_with_quant_gate": spearman_np(mc, qg),
            "query_norm_pearson_with_D_gate_abs_error": pearson_np(qnorm, gate_abs_d),
            "query_norm_spearman_with_D_gate_abs_error": spearman_np(qnorm, gate_abs_d),
            "conv_preconv_error_mean_ratio": float(np.mean(conv_all) / (np.mean(pre_all) + 1e-30)),
            **temporal,
            "output_mean_D": dmean,
            "output_mean_B_quantK_exactV": bmean,
            "output_mean_C_exactK_quantV": cmean,
            "keygate_share_of_D_error": bmean / (dmean + 1e-30),
            "value_share_of_D_error": cmean / (dmean + 1e-30),
            "additive_component_gap_BplusC_minus_D": bmean + cmean - dmean,
            "bootstrap_output_mean": float(np.mean(boots)),
            "bootstrap_output_ci95_low": float(np.percentile(boots, 2.5)),
            "bootstrap_output_ci95_high": float(np.percentile(boots, 97.5)),
            "bootstrap_note": "5000 sequence/chunk bootstrap samples, one of two chunks per domain; chunks are halves of one source per domain, so this is not representative independent-document validation",
        })


    rows = seq_rows + head_rows
    write_csv(OUT / "KEY_VALUE_GATE_ABLATIONS.csv", rows)
    write_csv(OUT / "GATE_PREDICTABILITY.csv", gate_pred)
    json_dump(OUT / "ABLATION_MANIFEST.json", {
        "event": "phase9_component_ablations",
        "representations": REPRESENTATIONS,
        "sequences": len(seqs),
        "positions": len(seqs) * 256,
        "wall_time_s": time.time() - t0,
        "logical_alias_note": "C/E and B/F outputs are mathematically identical in this architecture because value does not enter the contextual gate; they are separated only as diagnostic interpretations.",
    })
    print(json.dumps({"event": "phase9_component_ablations", "rows": len(rows), "gate_rows": len(gate_pred), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
