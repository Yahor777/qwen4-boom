#!/usr/bin/env python3
"""Compose/evaluate causal adaptive mixed-rate PLE candidates."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))

from phase11_common import HEADS, OUT, P10_OUT, WIDTH, json_dump, load_all, nominal_layout_bytes, summarize, write_csv  # noqa: E402
from phase9_common import decomposed_ple_forward  # noqa: E402
from evaluate_functional import eval_embedding  # noqa: E402
from ple_rc1_format import CONFIG_BY_NAME  # noqa: E402
from streaming_builder import direct_layout  # noqa: E402

CONFIG_INFO = {
    "pvq_b8_k256_exact_fullgram": {"short": "M17", "payload": 17, "shape_bytes_per_head": 16 * 256 * 8 * 2},
    "pvq_b4_k256_exact_fullgram": {"short": "H33", "payload": 33, "shape_bytes_per_head": 32 * 256 * 4 * 2},
    "pvq_b8_k64_exact_fullgram": {"short": "L13", "payload": 13, "shape_bytes_per_head": 16 * 64 * 8 * 2},
    "pvq_b8_k16_exact_fullgram": {"short": "X9", "payload": 9, "shape_bytes_per_head": 16 * 16 * 8 * 2},
    "pvq_b4_k16_exact_fullgram": {"short": "C17", "payload": 17, "shape_bytes_per_head": 32 * 16 * 4 * 2},
}
SCALE_BYTES_PER_HEAD = 256 * 2


def metadata_per_head(config: str) -> int:
    return CONFIG_INFO[config]["shape_bytes_per_head"] + SCALE_BYTES_PER_HEAD


def decode_state_config(path: Path, rows: dict, config: str) -> np.ndarray:
    z = np.load(path)
    if not (np.array_equal(z["row_id"], rows["ids"]) and np.array_equal(z["head"], rows["heads"])):
        raise ValueError(f"codec state row ordering mismatch: {path}")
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
    from phase5_common import bf16_round_np
    return bf16_round_np(scale[:, None] * shape).astype(np.float64)


def compose(rows: dict, q_by_config: dict, assignment: list[str]) -> np.ndarray:
    qout = np.zeros((len(rows["ids"]), WIDTH), dtype=np.float64)
    for h, cfg in enumerate(assignment):
        m = rows["heads"] == h
        qout[m] = q_by_config[cfg][m]
    return qout


def layout_for_assignment(assignment: list[str]) -> dict:
    nominal = nominal_layout_bytes([CONFIG_INFO[c]["payload"] for c in assignment], [metadata_per_head(c) for c in assignment])
    ids = [CONFIG_BY_NAME[c][0] for c in assignment]
    direct = direct_layout(ids)
    exact = 4096 + direct["metadata_len"] + direct["payload_len"]
    return {
        **nominal,
        "header_bytes": 4096,
        "nominal_header_bytes_unaligned": nominal["header_bytes"],
        "nominal_total_bytes_unaligned": nominal["total_bytes"],
        "total_bytes": exact,
        "total_decimal_gb": exact / 1e9,
        "metadata_bytes_including_alignment": direct["metadata_len"],
        "payload_bytes_including_alignment": direct["payload_len"],
        "layout_semantics": "exact PLE_RC1_DIRECT logical bytes with 4096-byte section alignment; nominal_total_bytes_unaligned retained only as diagnostic",
    }


def assignment_name(assignment: list[str]) -> str:
    return "".join(CONFIG_INFO[c]["short"] for c in assignment)


def build_assignments(ranking: list[dict]) -> dict[str, list[str]]:
    desc = [int(r["head"]) for r in ranking]
    asc = list(reversed(desc))
    M = "pvq_b8_k256_exact_fullgram"
    H = "pvq_b4_k256_exact_fullgram"
    L = "pvq_b8_k64_exact_fullgram"
    X = "pvq_b8_k16_exact_fullgram"

    def eq17(high_order: list[str], high_count: int) -> list[str]:
        # Exact nominal-average constraint: each H33 head adds16 bytes/row and each L13 head
        # saves4 bytes/row, so high_count requires 4*high_count low-rate heads.
        a = [M] * HEADS
        for h in high_order[:high_count]:
            a[h] = H
        for h in high_order[HEADS - 4 * high_count:]:
            a[h] = L
        return a

    def small13(protected_order: list[str], protected_count: int) -> list[str]:
        # Each M17 upgrade costs4 bytes/row and each X9 downgrade saves4 bytes/row.
        a = [L] * HEADS
        for h in protected_order[:protected_count]:
            a[h] = M
        for h in protected_order[HEADS - protected_count:]:
            a[h] = X
        return a

    out = {
        "uniform_pvq17": [M] * HEADS,
        "uniform_pvq13": [L] * HEADS,
        "uniform_control_c17": ["pvq_b4_k16_exact_fullgram"] * HEADS,
        "diagnostic_uniform_h33_overbudget": [H] * HEADS,
        "diagnostic_uniform_x9_small": [X] * HEADS,
    }
    for n in (1, 2, 3):
        out[f"causal_eq17_h{n}"] = eq17(desc, n)
    out["causal_eq17"] = out["causal_eq17_h2"]
    out["reverse_causal_eq17"] = eq17(asc, 2)
    for n in (1, 2, 3, 4, 5, 6, 7, 8):
        out[f"causal_small13_p{n}"] = small13(desc, n)
    out["causal_small13"] = out["causal_small13_p2"]
    out["reverse_causal_small13"] = small13(asc, 2)
    return out


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    rows, seqs, w, _grams = load_all()
    summary = __import__("json").loads((OUT / "HEAD_CAUSAL_SUMMARY.json").read_text())
    ranking = summary["calibration_head_importance_ranking"]
    if len(ranking) != HEADS:
        raise ValueError("missing causal ranking; run analyze_head_causal.py first")

    q_by_config = {}
    for cfg in ("pvq_b8_k256_exact_fullgram", "pvq_b8_k64_exact_fullgram", "pvq_b4_k16_exact_fullgram"):
        q_by_config[cfg] = decode_state_config(P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz", rows, cfg)
    for cfg in ("pvq_b4_k256_exact_fullgram", "pvq_b8_k16_exact_fullgram"):
        q_by_config[cfg] = decode_state_config(OUT / "EXTRA_PVQ_CODEC_STATE.npz", rows, cfg)

    assignments = build_assignments(ranking)
    pos = rows["pos"]
    exact_cache = {}
    hidden_cache = {}
    masks = {}
    cal_union = set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())
    for s in seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        exact_cache[s["index"]] = decomposed_ple_forward(emb, hidden, w)
        hidden_cache[s["index"]] = hidden
        seen_frac = np.mean([[int(r) in cal_union for r in rr] for rr in s["rows"]], axis=1)
        masks[s["index"]] = {"all": np.ones(256, dtype=bool), "majority_unseen": seen_frac < 0.5}

    pareto_rows = []
    sequence_metrics = {}
    layouts = {}
    uniform_pvq17_exact_bytes = layout_for_assignment(assignments["uniform_pvq17"])["total_bytes"]
    for name, assignment in assignments.items():
        layout = layout_for_assignment(assignment)
        layouts[name] = {"assignment": assignment, "assignment_compact": assignment_name(assignment), **layout}
        qrows = compose(rows, q_by_config, assignment)
        per_seq = {}
        for s in seqs:
            idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            qemb = torch.from_numpy(qrows[idx].reshape(256, HEADS * WIDTH).astype(np.float32))
            per_seq[s["index"]] = eval_embedding(qemb, exact_cache[s["index"]], hidden_cache[s["index"]], w)
        sequence_metrics[name] = per_seq
        for metric in ("value_rel", "value_cos", "key_rel", "key_cos", "gate_abs", "gated_rel", "output_rel"):
            for split in ("calibration", "validation"):
                for domain in sorted({s["domain"] for s in seqs}) + ["all"]:
                    subset = [s for s in seqs if s["split"] == split and (domain == "all" or s["domain"] == domain)]
                    if not subset:
                        continue
                    for stratum in ("all", "majority_unseen"):
                        vals = []
                        for s in subset:
                            vals.extend(per_seq[s["index"]][metric][masks[s["index"]][stratum]].tolist())
                        if not vals:
                            continue
                        pareto_rows.append({
                            "candidate": name,
                            "assignment_compact": assignment_name(assignment),
                            "metric": metric,
                            "split": split,
                            "domain": domain,
                            "stratum": stratum,
                            "positions": len(vals),
                            **summarize(vals),
                            "total_bytes": layout["total_bytes"],
                            "total_decimal_gb": layout["total_decimal_gb"],
                            "nominal_total_bytes_unaligned": layout["nominal_total_bytes_unaligned"],
                            "metadata_bytes_including_alignment": layout["metadata_bytes_including_alignment"],
                            "payload_bytes_including_alignment": layout["payload_bytes_including_alignment"],
                            "layout_semantics": layout["layout_semantics"],
                            "mean_payload_bytes_per_row": layout["mean_payload_bytes_per_row_weighted"],
                            "fits_pvq17_reference_budget": layout["total_bytes"] <= uniform_pvq17_exact_bytes,
                            "evidence": "MEASURED bounded exact PLE functional metrics; causal allocation fitted only on calibration; no downstream logits/KLD claim",
                        })

    write_csv(OUT / "PLE_PARETO.csv", pareto_rows)
    # Compact decision-oriented validation output summary.
    compact = []
    for name in assignments:
        vals = []
        vals_unseen = []
        for s in seqs:
            if s["split"] == "validation":
                vals.extend(sequence_metrics[name][s["index"]]["output_rel"].tolist())
                vals_unseen.extend(sequence_metrics[name][s["index"]]["output_rel"][masks[s["index"]]["majority_unseen"]].tolist())
        compact.append({
            "candidate": name,
            "validation_output_mean": float(np.mean(vals)),
            "validation_output_p90": float(np.percentile(vals, 90)),
            "validation_majority_unseen_output_mean": float(np.mean(vals_unseen)),
            "total_bytes": layouts[name]["total_bytes"],
            "total_decimal_gb": layouts[name]["total_decimal_gb"],
            "nominal_total_bytes_unaligned": layouts[name]["nominal_total_bytes_unaligned"],
        })
    base = next(r for r in compact if r["candidate"] == "uniform_pvq17")
    for r in compact:
        r["remaining_error_vs_uniform17"] = r["validation_output_mean"] / base["validation_output_mean"]
    json_dump(OUT / "ADAPTIVE_LAYOUTS.json", {"layouts": layouts, "compact_validation_summary": compact, "wall_time_s": time.time() - t0})
    print({"event": "phase11_adaptive_candidates", "rows": len(pareto_rows), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
