#!/usr/bin/env python3
"""Consolidate Phase 6 downstream sensitivity measurements."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase6/downstream_aware"


def read_rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def f(row, key):
    v = row.get(key, "")
    try:
        return float(v)
    except Exception:
        return float("nan")


def ranks(xs):
    order = sorted(enumerate(xs), key=lambda x: x[1])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][1] == order[i][1]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k][0]] = r
        i = j + 1
    return out


def pearson(xs, ys):
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs); vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def main():
    all_rows = []
    layer_files = sorted(OUT.glob("DOWNSTREAM_SENSITIVITY_L*.csv"))
    for path in layer_files:
        all_rows.extend(read_rows(path))
    if not all_rows:
        raise SystemExit("no downstream rows")
    fields = sorted({k for row in all_rows for k in row})
    with (OUT / "DOWNSTREAM_SENSITIVITY.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fields)
        w.writeheader(); w.writerows(all_rows)

    agg = [r for r in all_rows if r.get("domain") == "ALL" and f(r, "rc") == 0]
    zero = [r for r in agg if r.get("kind") == "zero"]
    nonzero = [r for r in agg if r.get("kind") != "zero"]
    layer_metrics = {}
    for layer in sorted({int(float(r.get("layer", -1))) for r in agg}):
        lnon = [r for r in nonzero if int(float(r.get("layer", -1))) == layer]
        xs = [f(r, "local_mean_relative_l2") for r in lnon]
        ys = [f(r, "mean_kld") for r in lnon]
        dirs = {}
        for r in lnon:
            if abs(f(r, "eps") - 0.10) < 1e-9:
                dirs.setdefault(r.get("kind"), []).append(f(r, "mean_kld"))
        direction_means = {k: sum(v) / len(v) for k, v in dirs.items() if v}
        ratio = None
        if len(direction_means) >= 2 and min(direction_means.values()) > 0:
            ratio = max(direction_means.values()) / min(direction_means.values())
        layer_metrics[str(layer)] = {
            "pearson_local_rel_l2_vs_mean_kld": pearson(xs, ys),
            "spearman_local_rel_l2_vs_mean_kld": pearson(ranks(xs), ranks(ys)) if len(xs) >= 2 else None,
            "direction_mean_kld_eps010": direction_means,
            "direction_max_min_ratio_eps010": ratio,
        }

    ratio = max((v["direction_max_min_ratio_eps010"] or 0.0) for v in layer_metrics.values())
    direction_means = {k: v["direction_mean_kld_eps010"] for k, v in layer_metrics.items()}
    pearson_mag = layer_metrics.get("10", {}).get("pearson_local_rel_l2_vs_mean_kld")
    spearman_mag = layer_metrics.get("10", {}).get("spearman_local_rel_l2_vs_mean_kld")

    domain_coverage = sorted({r.get("domain") for r in all_rows if r.get("domain") not in (None, "ALL")})
    zero_control = None
    if zero:
        z = zero[0]
        zero_control = {
            "mean_kld": f(z, "mean_kld"),
            "mean_abs_kld": f(z, "mean_abs_kld"),
            "mean_delta_nll": f(z, "mean_delta_nll"),
            "top1_agreement": f(z, "top1_agreement"),
            "hidden_l11_mean_rel_l2": f(z, "hidden_l11_mean_rel_l2"),
            "hidden_l20_mean_rel_l2": f(z, "hidden_l20_mean_rel_l2"),
            "hidden_l30_mean_rel_l2": f(z, "hidden_l30_mean_rel_l2"),
        }
    magnitude_by_kind = {}
    for r in nonzero:
        kind = r.get("kind")
        eps = f(r, "eps")
        if eps > 0:
            magnitude_by_kind.setdefault(kind, {})[str(eps)] = {
                "mean_kld": f(r, "mean_kld"),
                "kld_per_local_rel_l2": f(r, "mean_kld") / eps,
                "mean_delta_nll": f(r, "mean_delta_nll"),
                "ppl_ratio": f(r, "ppl_ratio"),
                "top1_agreement": f(r, "top1_agreement"),
            }

    quality = {
        "evidence_label": "MEASURED controlled isolated intervention; SURROGATE relative to full BF16 teacher",
        "zero_control": zero_control,
        "zero_control_gate": {
            "mean_kld_le_1e-6": zero_control is not None and abs(zero_control["mean_kld"]) <= 1e-6,
            "mean_delta_nll_le_1e-6": zero_control is not None and abs(zero_control["mean_delta_nll"]) <= 1e-6,
            "top1_agreement_is_1": zero_control is not None and zero_control["top1_agreement"] == 1.0,
        },
        "magnitude_predictor": {
            "pearson_local_rel_l2_vs_mean_kld": pearson_mag,
            "spearman_local_rel_l2_vs_mean_kld": spearman_mag,
            "note": "small bounded screen; random/self/roll directions are pooled, so this is not a universal quality predictor",
        },
        "magnitude_response_by_kind": {},
        "direction_impact_eps010": {
            "by_layer": direction_means,
            "max_min_ratio_across_layers": ratio,
            "experiment2_gate_ratio_ge2": ratio is not None and ratio >= 2.0,
        },
        "per_layer_predictor": layer_metrics,
        "domain_coverage": domain_coverage,
        "domain_coverage_count": len(domain_coverage),
        "coverage_gate_min5": len(domain_coverage) >= 5,
        "layers": sorted({int(float(r.get("layer", -1))) for r in agg}),
        "input_layer_files": [str(p) for p in layer_files],
    }
    quality["magnitude_response_by_kind"] = magnitude_by_kind
    (OUT / "LOGITS_QUALITY.json").write_text(json.dumps(quality, indent=2) + "\n")
    print(json.dumps({"rows": len(all_rows), "direction_ratio_eps010": ratio, "pearson": pearson_mag, "domains": len(domain_coverage)}))


if __name__ == "__main__":
    main()
