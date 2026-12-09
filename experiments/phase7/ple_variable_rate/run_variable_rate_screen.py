#!/usr/bin/env python3
"""Phase 7 mixed Scalar1/Scalar2 rate-distortion screen. CPU-only."""
from __future__ import annotations

import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from mixed_rate_layout import ADDED_SCALAR2_BYTES, HEADER_BYTES, index_overhead_bytes, total_bytes
from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES
from phase5_common import CACHE, LOCAL, REPO, RESULTS as P5_RESULTS, REVISION, SCALAR_LLOYD_CENTERS, WIDTH, load_ple_weights, ple_forward, scalar_rms_quantize_rows, sha256_file
from phase6_common import HEADS, TOTAL_ROWS, bf16_bits_to_float
from qwen4boom.hf_stream import HfStreamingCheckpoint
from run_compensation_screen import lowrank_correct

RESULTS = ROOT / "results" / "phase7" / "ple_variable_rate"
FRACTIONS = [0.0, 0.05, 0.07, 0.10, 0.20, 0.30, 0.42, 1.0]
SELECTORS = ["random", "calibration_frequency", "row_distortion", "projected_benefit", "combined_frequency_sensitivity", "oracle_encoding_projection"]
RANK16_ADAPTER_BYTES = (2048 * 16 + 16 * 2048) * 2 + 64
INDEX_OVERHEAD = index_overhead_bytes(TOTAL_ROWS)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def relerr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(0, -2).norm(dim=-1) / (b.flatten(0, -2).norm(dim=-1) + 1e-20)


def summarize(vals: np.ndarray) -> dict:
    if len(vals) == 0:
        return {"positions": 0, "mean": None, "median": None, "p90": None, "max": None}
    return {"positions": int(len(vals)), "mean": float(np.mean(vals)), "median": float(np.median(vals)), "p90": float(np.percentile(vals, 90)), "max": float(np.max(vals))}


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z.astype(np.float64) / float(1 << 64)


def head_for_rows(row_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(row_ids), dtype=np.int8)
    starts = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    ends = starts + np.array(PLE_HEAD_VOCAB_SIZES, dtype=np.int64)
    for h, (a, b) in enumerate(zip(starts, ends)):
        out[(row_ids >= a) & (row_ids < b)] = h
    return out


def build_or_load_gram() -> tuple[np.ndarray, dict]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "GRAM_BLOCKS.npz"
    if path.exists():
        z = np.load(path)
        return z["gram_combined"].astype(np.float32), {"artifact": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    key = w["key_proj"].float().numpy()
    value = w["value_proj"].float().numpy()
    p = np.concatenate([key, value], axis=0)
    g = (p.T @ p).astype(np.float32)
    blocks = np.stack([g[h * WIDTH:(h + 1) * WIDTH, h * WIDTH:(h + 1) * WIDTH] for h in range(HEADS)]).astype(np.float32)
    np.savez_compressed(path, gram_combined=g, within_head_blocks=blocks)
    return g, {"artifact": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def extract_teacher() -> tuple[list[dict], list[dict], list[str]]:
    z = np.load(LOCAL / "teacher_activations_s256_all.npz")
    manifest = json.loads((P5_RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    domains = []
    items = {"calibration": [], "validation": []}
    for m in manifest["sequences_meta"]:
        if m["domain"] not in domains:
            domains.append(m["domain"])
        pfx = f"s{m['index']}"
        items[m["split"]].append({
            "domain": m["domain"],
            "rows": z[f"{pfx}_rows"].astype(np.int64),
            "embedding": z[f"{pfx}_ple_embedding"].astype(np.float32),
            "hidden_r": torch.from_numpy(z[f"{pfx}_hidden_r"]).float(),
            "out": torch.from_numpy(z[f"{pfx}_ple_out"]).float(),
        })
    order = lambda arr: sorted(arr, key=lambda x: domains.index(x["domain"]))
    return order(items["calibration"]), order(items["validation"]), domains


def collect_teacher_rows(items: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, vals, counts = [], [], []
    for it in items:
        flat_ids = it["rows"].reshape(-1)
        flat_vals = it["embedding"].reshape(len(it["rows"]), HEADS, WIDTH).reshape(-1, WIDTH)
        u, inv, c = np.unique(flat_ids, return_inverse=True, return_counts=True)
        first = np.zeros(len(u), dtype=np.int64)
        seen = np.zeros(len(u), dtype=bool)
        for pos, j in enumerate(inv):
            if not seen[j]:
                first[j] = pos
                seen[j] = True
        ids.append(u)
        vals.append(flat_vals[first])
        counts.append(c)
    return np.concatenate(ids), np.concatenate(vals), np.concatenate(counts).astype(np.int32)


def build_row_stats(gram: np.ndarray, cal_items: list[dict], val_items: list[dict]) -> dict:
    cal_ids, cal_vals, cal_counts = collect_teacher_rows(cal_items)
    val_ids, val_vals, _vc = collect_teacher_rows(val_items)
    zr = np.load(ROOT / "data" / "phase6_random_rows.npz")
    random_ids = zr["ids"].astype(np.int64)
    random_vals = bf16_bits_to_float(zr["u16"].copy()).astype(np.float32)

    by_id: dict[int, dict] = {}
    def add(ids, vals, counts=None, random_flag=False, validation_flag=False):
        for i, x in enumerate(vals):
            rid = int(ids[i])
            rec = by_id.setdefault(rid, {"value": x.astype(np.float32), "count": 0, "random": False, "validation": False})
            if counts is not None:
                rec["count"] += int(counts[i])
            rec["random"] = rec["random"] or random_flag
            rec["validation"] = rec["validation"] or validation_flag
    add(cal_ids, cal_vals, cal_counts)
    add(val_ids, val_vals, validation_flag=True)
    add(random_ids, random_vals, random_flag=True)

    ids = np.array(sorted(by_id), dtype=np.int64)
    x = np.stack([by_id[int(r)]["value"] for r in ids]).astype(np.float32)
    heads = head_for_rows(ids)
    q1 = scalar_rms_quantize_rows(x, 1)
    q2 = scalar_rms_quantize_rows(x, 2)
    e1 = (q1 - x).astype(np.float32)
    e2 = (q2 - x).astype(np.float32)
    norm2 = np.sum(x.astype(np.float64) * x.astype(np.float64), axis=1) + 1e-30
    rel1 = np.sqrt(np.sum(e1.astype(np.float64) ** 2, axis=1) / norm2).astype(np.float32)
    rel2 = np.sqrt(np.sum(e2.astype(np.float64) ** 2, axis=1) / norm2).astype(np.float32)
    wsq1 = np.zeros(len(ids), dtype=np.float64)
    wsq2 = np.zeros(len(ids), dtype=np.float64)
    for h in range(HEADS):
        mask = heads == h
        if not np.any(mask):
            continue
        gh = gram[h * WIDTH:(h + 1) * WIDTH, h * WIDTH:(h + 1) * WIDTH].astype(np.float64)
        ee1 = e1[mask].astype(np.float64)
        ee2 = e2[mask].astype(np.float64)
        wsq1[mask] = np.sum((ee1 @ gh) * ee1, axis=1)
        wsq2[mask] = np.sum((ee2 @ gh) * ee2, axis=1)
    sensitivity = (wsq1 / norm2).astype(np.float32)
    proj_reduction = ((wsq1 - wsq2) / ADDED_SCALAR2_BYTES).astype(np.float32)
    unweighted_reduction = ((np.sum(e1.astype(np.float64) ** 2, axis=1) - np.sum(e2.astype(np.float64) ** 2, axis=1)) / ADDED_SCALAR2_BYTES).astype(np.float32)
    counts = np.array([by_id[int(r)]["count"] for r in ids], dtype=np.int32)
    in_random = np.array([by_id[int(r)]["random"] for r in ids], dtype=np.uint8)
    in_validation = np.array([by_id[int(r)]["validation"] for r in ids], dtype=np.uint8)
    added = np.full(len(ids), ADDED_SCALAR2_BYTES, dtype=np.uint8)
    out = RESULTS / "ROW_STATS.npz"
    np.savez_compressed(out, row_id=ids, head=heads, calibration_count=counts, scalar1_error=rel1, scalar2_error=rel2, sensitivity_proxy=sensitivity, projection_benefit_per_added_byte=proj_reduction, unweighted_benefit_per_added_byte=unweighted_reduction, added_bytes=added, in_random_sample=in_random, in_validation_sample=in_validation)
    pos = {int(r): i for i, r in enumerate(ids.tolist())}
    return {"path": out, "ids": ids, "heads": heads, "x": x, "q1": q1, "q2": q2, "counts": counts, "scalar1_error": rel1, "scalar2_error": rel2, "sensitivity": sensitivity, "proj_benefit": proj_reduction, "unweighted_benefit": unweighted_reduction, "in_random": in_random.astype(bool), "in_validation": in_validation.astype(bool), "pos": pos, "wsq1": wsq1, "wsq2": wsq2}


def fit_selectors(stats: dict) -> tuple[dict, list[dict]]:
    random_mask = stats["in_random"]
    scores_ref = {
        "row_distortion": stats["scalar1_error"][random_mask],
        "projected_benefit": stats["unweighted_benefit"][random_mask],
        "combined_frequency_sensitivity": ((1.0 + np.log1p(stats["counts"])) * stats["sensitivity"])[random_mask],
        "oracle_encoding_projection": stats["proj_benefit"][random_mask],
    }
    selectors = {}
    trace = []
    unique_cal_rows = int(np.sum(stats["counts"] > 0))
    reference_ids = stats["ids"][random_mask]
    reference_hash = splitmix64(reference_ids)
    reference_counts = stats["counts"][random_mask]
    reference_n = int(len(reference_ids))
    for f in FRACTIONS:
        n2 = int(round(TOTAL_ROWS * f))
        for sel in SELECTORS:
            rec = {"fraction": f, "n_scalar2_nominal": n2, "selector": sel, "threshold": None, "provenance": "", "reference_allocated": 0, "reference_rows": 0, "residual_unseen_fraction": None}
            rec["reference_rows"] = reference_n
            if f in (0.0, 1.0):
                rec["provenance"] = "endpoint; selector-independent"
                rec["reference_allocated"] = int(round(reference_n * f))
            elif sel == "random":
                rec["threshold"] = f
                rec["reference_allocated"] = int(np.sum(reference_hash < f))
                rec["provenance"] = "deterministic splitmix64 row-id hash; no data statistics"
            elif sel == "calibration_frequency":
                residual = max(0.0, (n2 - unique_cal_rows) / max(1, TOTAL_ROWS - unique_cal_rows))
                rec["threshold"] = residual
                rec["residual_unseen_fraction"] = residual
                rec["reference_allocated"] = int(np.sum((reference_counts > 0) | (reference_hash < residual)))
                rec["provenance"] = f"all {unique_cal_rows} calibration-observed rows first; unseen backfilled by row hash; calibration-only"
            else:
                vals = scores_ref[sel]
                threshold = float(np.quantile(vals, 1.0 - f, method="higher"))
                rec["threshold"] = threshold
                rec["reference_rows"] = int(len(vals))
                rec["reference_allocated"] = int(np.sum(vals >= threshold))
                rec["provenance"] = "quantile threshold fitted on split-independent random rows; original row encoding values only; no validation"
            selectors[(sel, f)] = rec
            trace.append({"selector": sel, "target_fraction": f, "threshold": rec["threshold"], "allocated_counts": rec["reference_allocated"], "reference_rows": rec["reference_rows"], "byte_total": total_bytes(n2), "split_provenance": rec["provenance"], "residual_unseen_fraction": rec["residual_unseen_fraction"]})
    return selectors, trace


def assign_bits(row_ids: np.ndarray, stats: dict, selector: str, fraction: float, spec: dict) -> np.ndarray:
    if fraction == 0.0:
        return np.ones(len(row_ids), dtype=np.uint8)
    if fraction == 1.0:
        return np.full(len(row_ids), 2, dtype=np.uint8)
    idx = np.array([stats["pos"][int(r)] for r in row_ids], dtype=np.int64)
    hval = splitmix64(row_ids)
    if selector == "random":
        return (hval < fraction).astype(np.uint8) + 1
    counts = stats["counts"][idx]
    if selector == "calibration_frequency":
        residual = float(spec["threshold"])
        return ((counts > 0) | (hval < residual)).astype(np.uint8) + 1
    if selector == "row_distortion":
        score = stats["scalar1_error"][idx]
    elif selector == "projected_benefit":
        score = stats["unweighted_benefit"][idx]
    elif selector == "combined_frequency_sensitivity":
        score = (1.0 + np.log1p(counts)) * stats["sensitivity"][idx]
    elif selector == "oracle_encoding_projection":
        score = stats["proj_benefit"][idx]
    else:
        raise ValueError(selector)
    return (score >= float(spec["threshold"])).astype(np.uint8) + 1


def mixed_scalar_quantize_embedding(embedding: np.ndarray, row_ids: np.ndarray, bits_flat: np.ndarray) -> np.ndarray:
    sh = embedding.shape
    x = embedding.reshape(-1, WIDTH).astype(np.float32)
    bits = bits_flat.astype(np.uint8)
    scale = np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + np.float32(1e-20)
    # scalar_rms_quantize_rows rounds scales through BF16; replicate exactly.
    from phase5_common import bf16_round_np
    scale = bf16_round_np(scale)
    y = x / scale
    out = np.empty_like(x, dtype=np.float32)
    for bit in (1, 2):
        mask = bits == bit
        if not np.any(mask):
            continue
        centers = SCALAR_LLOYD_CENTERS[bit]
        boundaries = (centers[:-1] + centers[1:]) / 2
        idx = np.searchsorted(boundaries, y[mask], side="right")
        from phase5_common import bf16_round_np
        out[mask] = bf16_round_np(centers[idx].astype(np.float32) * scale[mask])
    return out.reshape(sh).astype(np.float32)


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    gram, gram_info = build_or_load_gram()
    cal_items, val_items, domains = extract_teacher()
    stats = build_row_stats(gram, cal_items, val_items)
    selectors, trace = fit_selectors(stats)

    val_rows = np.stack([x["rows"] for x in val_items])
    val_emb_np = np.stack([x["embedding"] for x in val_items])
    hidden = torch.stack([x["hidden_r"] for x in val_items])
    target = torch.stack([x["out"] for x in val_items])
    val_emb = torch.from_numpy(val_emb_np).float()

    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)

    # Frequency strata are measurement-only. Validation counts are never selector input.
    cal_counts, val_counts = {}, {}
    cal_rows_union = set()
    for it in cal_items:
        u, c = np.unique(it["rows"], return_counts=True)
        cal_rows_union.update(int(x) for x in u)
        for r, cc in zip(u.tolist(), c.tolist()):
            cal_counts[int(r)] = cal_counts.get(int(r), 0) + int(cc)
    for it in val_items:
        u, c = np.unique(it["rows"], return_counts=True)
        for r, cc in zip(u.tolist(), c.tolist()):
            val_counts[int(r)] = val_counts.get(int(r), 0) + int(cc)

    adapter_path = ROOT / "results" / "phase6" / "ple_sensitive_coding" / "PHASE5_FROZEN_ADAPTERS_BF16.npz"
    az = np.load(adapter_path)
    def bf16_arr(a):
        return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32).copy())
    v_row = bf16_arr(az["embed_lowrank16_row/v"]).float()
    u_row = bf16_arr(az["embed_lowrank16_row/u"]).float()
    adapter_sha = hashlib.sha256(adapter_path.read_bytes()).hexdigest()

    domain_rows, position_rows, pareto = [], [], []
    eval_cache: dict[tuple[str, float], torch.Tensor] = {}
    allocation_actual_rows = []
    configs = []
    for f in FRACTIONS:
        # Endpoints are selector-independent; evaluate them once under the random label.
        for sel in (["random"] if f in (0.0, 1.0) else SELECTORS):
            configs.append((sel, f))
    for ci, (sel, frac) in enumerate(configs):
        spec = selectors[(sel, frac)]
        flat_ids = val_rows.reshape(-1)
        bits = assign_bits(flat_ids, stats, sel, frac, spec)
        key = (sel, frac)
        if key not in eval_cache:
            qnp = mixed_scalar_quantize_embedding(val_emb_np, val_rows, bits)
            eval_cache[key] = torch.from_numpy(qnp).float()
        eq_base = eval_cache[key]
        n2 = int(round(TOTAL_ROWS * frac))
        base_bytes = total_bytes(n2)
        alloc_frac = float(np.mean(bits == 2)) if len(bits) else 0.0
        allocation_actual_rows.append({"selector": sel, "target_fraction": frac, "validation_row_position_scalar2_fraction": alloc_frac, "validation_unique_scalar2_fraction": float(np.mean(assign_bits(np.unique(flat_ids), stats, sel, frac, spec) == 2))})
        for compensated in (False, True):
            method = f"{sel}__f{frac:g}" + ("__rank16frozen" if compensated else "")
            eq = lowrank_correct(eq_base, v_row, u_row) if compensated else eq_base
            _k, _v, out = ple_forward(eq, hidden, w)
            errs = relerr(out, target).reshape(len(domains), -1).numpy()
            input_errs = relerr(eq, val_emb).reshape(len(domains), -1).numpy()
            total = base_bytes + (RANK16_ADAPTER_BYTES if compensated else 0)
            for di, domain in enumerate(domains):
                rows = val_items[di]["rows"]
                row_seen = np.isin(rows, list(cal_rows_union))
                seen_frac = row_seen.reshape(len(rows), -1).mean(axis=1)
                flat_rows = rows.reshape(-1)
                singleton = np.array([val_counts.get(int(r), 0) == 1 for r in flat_rows]).reshape(len(rows), -1)
                probe_singleton = np.array([(val_counts.get(int(r), 0) + cal_counts.get(int(r), 0)) == 1 for r in flat_rows]).reshape(len(rows), -1)
                masks = {
                    "all": np.ones(len(rows), dtype=bool),
                    "all_seen_union": seen_frac == 1.0,
                    "majority_unseen_union": seen_frac < 0.5,
                    "mostly_unseen_75pct": seen_frac <= 0.25,
                    "all_unseen_union": seen_frac == 0.0,
                    "any_validation_singleton": singleton.any(axis=1),
                    "any_probe_singleton": probe_singleton.any(axis=1),
                }
                for stratum, mask in masks.items():
                    vals = errs[di][mask]
                    invals = input_errs[di][mask]
                    summ = summarize(vals)
                    domain_rows.append({"method": method, "selector": sel, "fraction": frac, "compensated": compensated, "split": "validation", "domain": domain, "stratum": stratum, **summ, "input_mean": float(np.mean(invals)) if len(invals) else None, "total_bytes": total})
                for pos in range(len(rows)):
                    position_rows.append({"method": method, "selector": sel, "fraction": frac, "compensated": compensated, "domain": domain, "position": pos, "seen_row_fraction_calibration_union": float(seen_frac[pos]), "any_validation_singleton_row": bool(singleton.any(axis=1)[pos]), "any_probe_singleton_row": bool(probe_singleton.any(axis=1)[pos]), "ple_input_rel_l2": float(input_errs[di, pos]), "ple_output_rel_l2": float(errs[di, pos]), "total_bytes": total})
        print(json.dumps({"event": "evaluated_config", "index": ci + 1, "configs": len(configs), "selector": sel, "fraction": frac}), flush=True)

    def aggregate_rows(method: str, stratum: str) -> list[dict]:
        return [r for r in domain_rows if r["method"] == method and r["stratum"] == stratum]

    methods = sorted({r["method"] for r in domain_rows})
    for method in methods:
        allv = aggregate_rows(method, "all")
        single = aggregate_rows(method, "any_probe_singleton")
        unseen = aggregate_rows(method, "majority_unseen_union")
        pos = [float(r["ple_output_rel_l2"]) for r in position_rows if r["method"] == method]
        inpos = [float(r["ple_input_rel_l2"]) for r in position_rows if r["method"] == method]
        first = allv[0]
        pareto.append({
            "method": method,
            "selector": first["selector"],
            "scalar2_fraction": first["fraction"],
            "compensated": first["compensated"],
            "total_bytes": first["total_bytes"],
            "total_decimal_gb": first["total_bytes"] / 1e9,
            "validation_input_mean": sum(float(r["input_mean"]) for r in allv) / len(allv),
            "validation_input_p90_position": float(np.percentile(inpos, 90)),
            "validation_output_mean": sum(float(r["mean"]) for r in allv) / len(allv),
            "validation_output_p90_position": float(np.percentile(pos, 90)),
            "validation_output_worst_domain_mean": max(float(r["mean"]) for r in allv),
            "validation_output_worst_domain_p90": max(float(r["p90"]) for r in allv),
            "validation_output_max_position": max(pos),
            "validation_probe_singleton_mean": sum(float(r["mean"]) for r in single) / len(single),
            "validation_majority_unseen_mean": sum(float(r["mean"]) for r in unseen) / len(unseen),
        })

    write_csv(RESULTS / "DOMAIN_RESULTS.csv", domain_rows)
    write_csv(RESULTS / "POSITION_RESULTS.csv", position_rows)
    write_csv(RESULTS / "PLE_RATE_DISTORTION.csv", pareto)
    write_csv(RESULTS / "ALLOCATION_TRACE.csv", trace)
    write_csv(RESULTS / "ALLOCATION_ACTUAL_VALIDATION.csv", allocation_actual_rows)

    scenarios = []
    for name, budget in [("qmoe_0.907429_text", 3_993_000_000), ("qmoe_0.907429_multimodal", 3_090_000_000), ("phase6_vq_1.111_text", 3_173_000_000)]:
        max_n2 = int((budget - HEADER_BYTES - INDEX_OVERHEAD - TOTAL_ROWS * 18) // ADDED_SCALAR2_BYTES)
        scenarios.append({"scenario": name, "budget_bytes": budget, "max_scalar2_rows": max_n2, "max_scalar2_fraction": max_n2 / TOTAL_ROWS, "scalar1_fits": total_bytes(0) <= budget})
    scenarios.append({"scenario": "phase6_vq_1.111_multimodal", "budget_bytes": None, "max_scalar2_rows": 0, "max_scalar2_fraction": 0.0, "scalar1_fits": False, "note": "user-supplied storage scenario states Scalar1 already does not fit; exact budget not provided"})
    physical = {
        "evidence": "ANALYTICAL(exact format accounting) + PROJECTED(full-table byte totals)",
        "layout": "64-byte header; LSB-first 1-bit row bitmap; uint32 prefix rank counters every 512 rows including initial and final entries; row payloads in row-id order; Scalar1 18 bytes, Scalar2 34 bytes",
        "total_rows": TOTAL_ROWS,
        "bitmap_plus_rank_index_overhead_bytes": INDEX_OVERHEAD,
        "header_bytes": HEADER_BYTES,
        "scalar1_only_bytes": total_bytes(0),
        "full_scalar2_bytes": total_bytes(TOTAL_ROWS),
        "offset_formula": "header+bitmap+counters+row*18+rank_before_row*16",
        "scenarios": scenarios,
    }
    (RESULTS / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n")
    audit = {
        "evidence": "MEASURED(bounded validation local functional screen) + PROJECTED(full-table bytes)",
        "validation_used_for_selector_or_threshold": False,
        "oracle_note": "oracle_encoding_projection uses original row values and projection Gram only; validation-frequency oracle is disallowed and not used",
        "random_row_overlap": {"random_validation_overlap_count": int(np.sum((stats["in_random"]) & (stats["in_validation"]))), "random_calibration_overlap_count": int(np.sum((stats["in_random"]) & (stats["counts"] > 0))), "overlap_policy": "random rows are selected independently; overlap is measured, not filtered"},
        "teacher_archive_sha256": sha256_file(LOCAL / "teacher_activations_s256_all.npz"),
        "random_rows_sha256": sha256_file(ROOT / "data" / "phase6_random_rows.npz"),
        "row_stats_sha256": sha256_file(stats["path"]),
        "gram": gram_info,
        "adapter": {"path": "results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz", "sha256": adapter_sha, "adapter_bytes": RANK16_ADAPTER_BYTES, "training": "frozen PR19/PR22 export; no Phase7 retraining"},
        "runtime": {"wall_time_s": time.time() - t0, "peak_rss_bytes_linux_ru_maxrss": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), "cuda_visible_devices": ""},
    }
    (RESULTS / "VARIABLE_RATE_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "phase7_variable_rate_complete", "wall_time_s": time.time() - t0, "methods": len(methods), "domain_rows": len(domain_rows)}), flush=True)


if __name__ == "__main__":
    main()
