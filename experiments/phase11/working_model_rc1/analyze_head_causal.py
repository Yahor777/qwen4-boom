#!/usr/bin/env python3
"""Exact bounded causal ablations for all 16 Qwen4 PLE heads."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_common import HEADS, OUT, WIDTH, compare_forward, json_dump, load_all, rel_l2, summarize, unseen_masks, write_csv  # noqa: E402

METRICS = ("key_rel", "value_rel", "gate_abs", "gated_rel", "output_rel")


def emb_with_heads(emb: torch.Tensor, heads: list[int], replacement: torch.Tensor | None) -> torch.Tensor:
    x = emb.clone()
    for h in heads:
        sl = slice(h * WIDTH, (h + 1) * WIDTH)
        if replacement is None:
            x[:, sl] = 0.0
        else:
            x[:, sl] = replacement[h]
    return x


def add_metrics(store: dict, key: tuple, met: dict[str, np.ndarray], mask: np.ndarray) -> None:
    if not np.any(mask):
        return
    store[key].append({m: met[m][mask].copy() for m in met})


def main() -> None:
    t0 = time.time()
    rows_unique, seqs, w, _grams = load_all()
    masks = unseen_masks(seqs)
    # Calibration-only mean row per head: replacement diagnostic never uses validation statistics.
    cal = rows_unique["cal_counts"] > 0
    mean_head = np.zeros((HEADS, WIDTH), dtype=np.float32)
    for h in range(HEADS):
        m = cal & (rows_unique["heads"] == h)
        mean_head[h] = rows_unique["values"][m].mean(axis=0).astype(np.float32)
    mean_head_t = torch.from_numpy(mean_head)

    store = defaultdict(list)
    pair_store = defaultdict(list)
    forward_count = 0

    for s in seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        # Exact output is the teacher tensor; run once to expose aligned component tensors.
        from phase9_common import decomposed_ple_forward
        exact_fwd = decomposed_ple_forward(emb, hidden, w)
        forward_count += 1
        exact_out = exact_fwd["out"]
        um = masks[s["index"]]

        head_fwd = {}
        head_metrics = {}
        for h in range(HEADS):
            for mode, replacement in (("zero", None), ("mean", mean_head_t)):
                qemb = emb_with_heads(emb, [h], replacement)
                fwd = decomposed_ple_forward(qemb, hidden, w)
                forward_count += 1
                if mode == "zero":
                    head_fwd[h] = fwd
                met = compare_forward(fwd, exact_fwd)
                head_metrics[(h, mode)] = met
                for stratum, mask in (("all", np.ones(256, dtype=bool)), ("unseen", um["per_head"][:, h])):
                    add_metrics(store, (f"head_{mode}", str(h), s["split"], s["domain"], stratum), met, mask)

        for group, heads in (("bigram", list(range(8))), ("trigram", list(range(8, 16)))):
            for mode, replacement in (("zero", None), ("mean", mean_head_t)):
                qemb = emb_with_heads(emb, heads, replacement)
                fwd = decomposed_ple_forward(qemb, hidden, w)
                forward_count += 1
                met = compare_forward(fwd, exact_fwd)
                gmask = um["bigram_majority"] if group == "bigram" else um["trigram_majority"]
                for stratum, mask in (("all", np.ones(256, dtype=bool)), ("unseen", gmask)):
                    add_metrics(store, (f"group_{mode}", group, s["split"], s["domain"], stratum), met, mask)

        components = {
            "key_zero": decomposed_ple_forward(emb, hidden, w, key_input=torch.zeros_like(exact_fwd["key"])),
            "value_zero": decomposed_ple_forward(emb, hidden, w, value_input=torch.zeros_like(exact_fwd["value"])),
            "gate_constant_half": decomposed_ple_forward(emb, hidden, w, gate_override=torch.zeros_like(exact_fwd["gate_pre"])),
            "conv_none": decomposed_ple_forward(emb, hidden, w, conv_mode="none"),
        }
        forward_count += len(components)
        for comp, fwd in components.items():
            met = compare_forward(fwd, exact_fwd)
            for stratum, mask in (("all", np.ones(256, dtype=bool)), ("unseen", um["majority"])):
                add_metrics(store, ("component", comp, s["split"], s["domain"], stratum), met, mask)

        # Pairwise nonlinear interactions under zero ablation.  The interaction vector is
        # out(h,j)-out(h)-out(j)+out(0), measured per position after the exact causal conv.
        for h1 in range(HEADS):
            for h2 in range(h1 + 1, HEADS):
                qemb = emb_with_heads(emb, [h1, h2], None)
                fwd = decomposed_ple_forward(qemb, hidden, w)
                forward_count += 1
                inter = fwd["out"] - head_fwd[h1]["out"] - head_fwd[h2]["out"] + exact_out
                inter_rel = (torch.linalg.vector_norm(inter, dim=-1) / (torch.linalg.vector_norm(exact_out, dim=-1) + 1e-12)).numpy()
                joint_rel = rel_l2(fwd["out"], exact_out).numpy()
                mask_unseen = um["per_head"][:, h1] | um["per_head"][:, h2]
                for stratum, mask in (("all", np.ones(256, dtype=bool)), ("unseen_either", mask_unseen)):
                    if np.any(mask):
                        pair_store[(f"{h1}_{h2}", s["split"], s["domain"], stratum)].append({
                            "interaction_rel": inter_rel[mask].copy(),
                            "output_rel": joint_rel[mask].copy(),
                        })
        del head_fwd

    out_rows = []
    def emit_rows(source_store, pair=False):
        grouped = defaultdict(list)
        for key, vals in source_store.items():
            grouped[key].extend(vals)
            if pair:
                subject, split, domain, stratum = key
                grouped[(subject, split, "all", stratum)].extend(vals)
            else:
                subject_type, subject, split, domain, stratum = key
                grouped[(subject_type, subject, split, "all", stratum)].extend(vals)
        for key, vals in grouped.items():
            merged = {}
            metric_names = vals[0].keys()
            for m in metric_names:
                merged[m] = np.concatenate([v[m] for v in vals])
            if pair:
                subject, split, domain, stratum = key
                base = {"subject_type": "pair_zero_interaction", "subject": subject, "group": "pair", "split": split, "domain": domain, "stratum": stratum}
            else:
                subject_type, subject, split, domain, stratum = key
                if subject_type.startswith("head"):
                    hh = int(subject)
                    group = "bigram" if hh < 8 else "trigram"
                elif subject in {"bigram", "trigram"}:
                    group = subject
                else:
                    group = "all_heads"
                base = {"subject_type": subject_type, "subject": subject, "group": group, "split": split, "domain": domain, "stratum": stratum}
            row = dict(base)
            row["positions"] = len(next(iter(merged.values())))
            for m, arr in merged.items():
                sm = summarize(arr)
                for stat, val in sm.items():
                    row[f"{m}_{stat}"] = val
            row["evidence"] = "MEASURED exact bounded causal PLE ablation; validation used only for evaluation strata, not fitting"
            out_rows.append(row)

    emit_rows(store, pair=False)
    emit_rows(pair_store, pair=True)
    write_csv(OUT / "HEAD_CAUSAL.csv", out_rows)

    # Compact calibration-only ranking used downstream for bit allocation.  Validation rows remain evaluation-only.
    ranking = []
    for r in out_rows:
        if r["subject_type"] == "head_mean" and r["split"] == "calibration" and r["domain"] == "all" and r["stratum"] == "all":
            ranking.append({
                "head": int(r["subject"]),
                "group": r["group"],
                "output_rel_mean": r["output_rel_mean"],
                "output_rel_p90": r["output_rel_p90"],
                "key_rel_mean": r["key_rel_mean"],
                "value_rel_mean": r["value_rel_mean"],
                "gate_abs_mean": r["gate_abs_mean"],
            })
    ranking.sort(key=lambda x: x["output_rel_mean"], reverse=True)
    json_dump(OUT / "HEAD_CAUSAL_SUMMARY.json", {
        "forward_evaluations": forward_count,
        "calibration_head_importance_ranking": ranking,
        "bigram_heads": list(range(8)),
        "trigram_heads": list(range(8, 16)),
        "notes": [
            "zero ablation measures exact necessity but changes input scale",
            "mean ablation uses calibration-only per-head mean replacement and is the allocation importance signal",
            "pair interaction uses zero ablation and exact causal convolution; it is not a frequency importance proxy",
        ],
    })
    json_dump(OUT / "HEAD_CAUSAL_AUDIT.json", {"wall_time_s": time.time() - t0})
    print({"event": "phase11_head_causal", "rows": len(out_rows), "forwards": forward_count, "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
