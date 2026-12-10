#!/usr/bin/env python3
"""Experiment 4 bounded screen: key/value-sensitive static allocation and context-gated dynamic diagnostics."""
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
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
sys.path.insert(0, str(ROOT / "experiments"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES  # noqa: E402
from phase5_common import scalar_rms_quantize_rows  # noqa: E402
from phase9_common import (  # noqa: E402
    HEADS,
    OUT,
    WIDTH,
    decomposed_ple_forward,
    load_teacher,
    load_weights,
    mixed_total_bytes,
    nominal_mixed_rows,
    rel_l2,
    splitmix64,
)

ADDED_BYTES = 16


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bf16_bits_to_float(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def head_for_rows(row_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(row_ids), dtype=np.int8)
    starts = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    ends = starts + np.array(PLE_HEAD_VOCAB_SIZES, dtype=np.int64)
    for h, (a, b) in enumerate(zip(starts, ends)):
        out[(row_ids >= a) & (row_ids < b)] = h
    return out


def collect_unique(ids_parts, vals_parts, counts_parts=None):
    by = {}
    for pi, (ids, vals) in enumerate(zip(ids_parts, vals_parts)):
        counts = counts_parts[pi] if counts_parts is not None else np.ones(len(ids), dtype=np.int32)
        for i, rid in enumerate(ids):
            rec = by.setdefault(int(rid), {"value": vals[i].astype(np.float32), "count": 0})
            rec["count"] += int(counts[i])
    ids = np.array(sorted(by), dtype=np.int64)
    return ids, np.stack([by[int(r)]["value"] for r in ids]), np.array([by[int(r)]["count"] for r in ids], dtype=np.int32)


def evaluate_embedding(qemb: torch.Tensor, exact: dict, hidden: torch.Tensor, w: dict) -> float:
    q = decomposed_ple_forward(qemb, hidden, w)
    return float(rel_l2(q["out"], exact["out"]).mean())


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    _z, seqs = load_teacher()
    w = load_weights()
    val_seqs = [s for s in seqs if s["split"] == "validation"]
    cal_seqs = [s for s in seqs if s["split"] == "calibration"]

    ids_parts = []
    vals_parts = []
    counts_parts = []
    flags_random = []
    flags_validation = []
    for split_seqs, is_val in ((cal_seqs, False), (val_seqs, True)):
        for s in split_seqs:
            flat_ids = s["rows"].reshape(-1)
            flat_vals = s["embedding"].reshape(256, HEADS, WIDTH).reshape(-1, WIDTH)
            u, inv, c = np.unique(flat_ids, return_inverse=True, return_counts=True)
            first = np.zeros(len(u), dtype=np.int64)
            seen = np.zeros(len(u), dtype=bool)
            for pos, j in enumerate(inv):
                if not seen[j]:
                    first[j] = pos; seen[j] = True
            # Validation occurrences must not influence allocation.  Their original row values are
            # retained only because encoding a row may use its own value; frequency counts are zeroed.
            ids_parts.append(u); vals_parts.append(flat_vals[first]); counts_parts.append((np.zeros_like(c) if is_val else c).astype(np.int32))
            flags_random.append(np.zeros(len(u), dtype=bool)); flags_validation.append(np.full(len(u), is_val, dtype=bool))
    zr = np.load(ROOT / "data" / "phase6_random_rows.npz")
    ids_parts.append(zr["ids"].astype(np.int64))
    vals_parts.append(bf16_bits_to_float(zr["u16"].copy()).astype(np.float32))
    counts_parts.append(np.zeros(len(zr["ids"]), dtype=np.int32))
    flags_random.append(np.ones(len(zr["ids"]), dtype=bool)); flags_validation.append(np.zeros(len(zr["ids"]), dtype=bool))

    # Merge manually while preserving random/validation provenance flags.
    by = {}
    for ids, vals, counts, fr, fv in zip(ids_parts, vals_parts, counts_parts, flags_random, flags_validation):
        for i, rid in enumerate(ids):
            rec = by.setdefault(int(rid), {"value": vals[i].astype(np.float32), "count": 0, "random": False, "validation": False})
            rec["count"] += int(counts[i])
            rec["random"] = rec["random"] or bool(fr[i])
            rec["validation"] = rec["validation"] or bool(fv[i])
    ids = np.array(sorted(by), dtype=np.int64)
    x = np.stack([by[int(r)]["value"] for r in ids]).astype(np.float32)
    counts = np.array([by[int(r)]["count"] for r in ids], dtype=np.int32)
    random_mask = np.array([by[int(r)]["random"] for r in ids], dtype=bool)
    pos = {int(r): i for i, r in enumerate(ids)}
    heads = head_for_rows(ids)

    key_w = w["key_proj"].float().numpy()
    value_w = w["value_proj"].float().numpy()
    q1 = scalar_rms_quantize_rows(x, 1)
    q2 = scalar_rms_quantize_rows(x, 2)
    e1 = (q1 - x).astype(np.float64)
    e2 = (q2 - x).astype(np.float64)
    norm2 = np.sum(x.astype(np.float64) ** 2, axis=1) + 1e-30
    sens = {"row_distortion": np.sqrt(np.sum(e1 * e1, axis=1) / norm2)}
    for name, mat in (("key", key_w), ("value", "value"), ("joint", "joint")):
        pass
    for name, mat in (("key", key_w), ("value", value_w)):
        num1 = np.zeros(len(ids)); num2 = np.zeros(len(ids))
        for h in range(HEADS):
            mask = heads == h
            if not np.any(mask):
                continue
            sl = slice(h * WIDTH, (h + 1) * WIDTH)
            a = mat[:, sl].astype(np.float64)
            g = a.T @ a
            num1[mask] = np.sum((e1[mask] @ g) * e1[mask], axis=1)
            num2[mask] = np.sum((e2[mask] @ g) * e2[mask], axis=1)
        sens[f"{name}_sensitivity"] = num1 / norm2
        sens[f"{name}_benefit"] = (num1 - num2) / (norm2 * ADDED_BYTES)
    sens["joint_sensitivity"] = sens["key_sensitivity"] + sens["value_sensitivity"]
    sens["joint_benefit"] = sens["key_benefit"] + sens["value_benefit"]
    for base in ("key", "value", "joint"):
        sens[f"frequency_{base}"] = (1.0 + np.log1p(counts)) * sens[f"{base}_sensitivity"]

    np.savez_compressed(
        OUT / "ROW_KV_SENSITIVITY.npz",
        row_id=ids,
        head=heads,
        calibration_count=counts,
        in_random_sample=random_mask.astype(np.uint8),
        **{k: np.asarray(v, dtype=np.float32) for k, v in sens.items()},
    )

    selectors = ["key_sensitivity", "value_sensitivity", "joint_sensitivity", "frequency_key", "frequency_value", "frequency_joint", "joint_benefit"]
    thresholds = {}
    frac = 0.07
    trace = []
    for sel in selectors + ["random"]:
        if sel == "random":
            thresholds[sel] = frac
            allocated = int(np.sum(splitmix64(ids[random_mask]) < frac))
        else:
            vals = sens[sel][random_mask]
            thresholds[sel] = float(np.quantile(vals, 1.0 - frac, method="higher"))
            allocated = int(np.sum(vals >= thresholds[sel]))
        trace.append({"selector": sel, "target_fraction": frac, "threshold": thresholds[sel], "reference_allocated_rows": allocated, "reference_rows": int(np.sum(random_mask)), "provenance": "threshold fitted on split-independent random rows plus encoding-own values; validation excluded"})

    rows = []
    exact_cache = {}
    hidden_cache = {}
    for s in val_seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        exact_cache[s["index"]] = decomposed_ple_forward(emb, hidden, w)
        hidden_cache[s["index"]] = hidden

    def assign(flat_ids: np.ndarray, sel: str) -> np.ndarray:
        idx = np.array([pos[int(r)] for r in flat_ids], dtype=np.int64)
        if sel == "random":
            return (splitmix64(flat_ids) < frac).astype(np.uint8) + 1
        return (sens[sel][idx] >= thresholds[sel]).astype(np.uint8) + 1

    def eval_mixed(sel: str) -> dict:
        outs = []
        upgraded_union = set()
        for s in val_seqs:
            flat_ids = s["rows"].reshape(-1)
            bits = assign(flat_ids, sel)
            upgraded_union.update(flat_ids[bits == 2].tolist())
            flat_rows = s["embedding"].reshape(-1, WIDTH)
            qflat = np.empty_like(flat_rows, dtype=np.float32)
            for bit in (1, 2):
                mask = bits == bit
                if np.any(mask):
                    qflat[mask] = scalar_rms_quantize_rows(flat_rows[mask], int(bit))
            qemb = torch.from_numpy(qflat.reshape(256, HEADS * WIDTH))
            outs.append(evaluate_embedding(qemb, exact_cache[s["index"]], hidden_cache[s["index"]], w))
        n2 = nominal_mixed_rows(frac)
        total = mixed_total_bytes(n2)
        return {
            "representation": f"static7_{sel}",
            "selector": sel,
            "kind": "static_key_value_allocation",
            "validation_mean_output_rel_l2": float(np.mean(outs)),
            "validation_worst_sequence_output_rel_l2": float(np.max(outs)),
            "validation_upgraded_unique_rows": len(upgraded_union),
            "validation_upgraded_row_fraction_of_position_rows": None,
            "bytes_per_row_nominal": total / 160_003_584,
            "total_ple_decimal_gb_nominal": total / 1e9,
            "physical_note": "nominal exact-quota byte total; actual full-table fraction uncertain because thresholds use sampled reference rows",
        }

    for sel in selectors + ["random"]:
        rows.append(eval_mixed(sel))

    # Dynamic context-gated diagnostic.  Level-1 Scalar1 is used to compute the gate, then the
    # top fraction positions in each sequence are upgraded.  Storage is a strict lower bound:
    # base Scalar1 for all rows plus Scalar2 upgrade bits only for the union of rows ever selected
    # in this bounded validation corpus; indexing and unavailable future tail rows are omitted.
    for gate_source in ("scalar1", "exact_oracle"):
        outs = []
        selected_union = set()
        selected_positions = 0
        for s in val_seqs:
            flat_rows = s["embedding"].reshape(-1, WIDTH)
            q1flat = scalar_rms_quantize_rows(flat_rows, 1)
            q1emb = torch.from_numpy(q1flat.reshape(256, HEADS * WIDTH))
            hidden = hidden_cache[s["index"]]
            if gate_source == "scalar1":
                g = decomposed_ple_forward(q1emb, hidden, w)["gate_pre"].reshape(256, -1).abs().mean(dim=1).numpy()
            else:
                g = exact_cache[s["index"]]["gate_pre"].reshape(256, -1).abs().mean(dim=1).numpy()
            nsel = int(np.ceil(len(g) * frac))
            chosen_pos = np.argsort(-g)[:nsel]
            selected_positions += len(chosen_pos)
            bits = np.ones(len(flat_ids := s["rows"].reshape(-1)), dtype=np.uint8)
            pos_index = np.repeat(np.arange(256), HEADS)
            bits[np.isin(pos_index, chosen_pos)] = 2
            selected_union.update((flat_ids[bits == 2]).tolist())
            qflat = q1flat.copy()
            mask = bits == 2
            qflat[mask] = scalar_rms_quantize_rows(flat_rows[mask], 2)
            qemb = torch.from_numpy(qflat.reshape(256, HEADS * WIDTH))
            outs.append(evaluate_embedding(qemb, exact_cache[s["index"]], hidden, w))
        lower_bytes = 160_003_584 * 18 + len(selected_union) * ADDED_BYTES
        rows.append({
            "representation": f"dynamic7_{gate_source}",
            "selector": f"context_gate_{gate_source}",
            "kind": "context_dependent_dynamic_diagnostic",
            "validation_mean_output_rel_l2": float(np.mean(outs)),
            "validation_worst_sequence_output_rel_l2": float(np.max(outs)),
            "validation_upgraded_unique_rows": len(selected_union),
            "validation_upgraded_row_fraction_of_position_rows": (selected_positions * HEADS) / (len(val_seqs) * 256 * HEADS),
            "validation_upgraded_unique_row_fraction_of_position_rows": len(selected_union) / (len(val_seqs) * 256 * HEADS),
            "bytes_per_row_nominal": lower_bytes / 160_003_584,
            "total_ple_decimal_gb_nominal": lower_bytes / 1e9,
            "physical_note": "optimistic lower bound only: omits dynamic bitmap/index metadata and, more importantly, only counts rows selected in bounded validation rather than every row selectable in deployment",
        })

    write_csv(OUT / "KEY_VALUE_ALLOCATION.csv", rows)
    write_csv(OUT / "ALLOCATION_TRACE_PHASE9.csv", trace)
    print(json.dumps({"event": "phase9_key_value_allocation", "rows": len(rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
