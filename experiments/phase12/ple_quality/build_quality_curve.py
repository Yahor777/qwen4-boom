#!/usr/bin/env python3
"""Build the bounded physical size/local-quality/downstream-evidence frontier."""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

from phase12_common import (
    HEADS,
    OUT,
    RESEARCH,
    VALID_ROW_END,
    compare_forward,
    decomposed_ple_forward,
    generic_direct_layout,
    json_dump,
    load_all,
    rel_l2_rows,
    summarize,
    unseen_masks,
    write_csv,
)
from ple_codecs import codec_specs, decode_rows, encode_rows

ORDER = [
    "pvq9_x9",
    "pvq13_l13",
    "pvq17_m17",
    "scalar_lloyd1_rms",
    "pvq33_h33",
    "scalar_lloyd2_rms",
    "scalar_lloyd3_rms",
    "scalar_lloyd4_rms",
    "gguf_q4_0",
    "gguf_iq4_nl",
    "gguf_q8_0",
    "bf16_exact",
]


def external_gguf_sizes() -> dict:
    inv = json.loads((RESEARCH / "input_evidence" / "EXTERNAL_GGUF_INVENTORY.json").read_text())
    files = inv["repos"]["ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"]["files"]
    sizes = {x["path"]: int(x["size_bytes"]) for x in files}
    return {
        "bf16_exact": sizes["ngram/Qwen4-35B-A3B-ngram-BF16.gguf"],
        "gguf_q8_0": sizes["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
    }


def downstream_evidence() -> dict:
    out = {}
    qm = list(csv.DictReader((RESEARCH / "input_evidence" / "PR40_QUALITY_MATRIX.csv").open()))
    for arm, codec in [("exact_reference", "bf16_exact"), ("compressed_ple_only", "scalar_lloyd1_rms")]:
        rows = [r for r in qm if r["component_set"] == arm]
        allr = next(r for r in rows if r["domain"] == "ALL")
        worst = max((r for r in rows if r["domain"] != "ALL"), key=lambda r: float(r["mean_kl"]))
        domain_vals = [float(r["mean_kl"]) for r in rows if r["domain"] != "ALL"]
        out[codec] = {
            "mean_kl": float(allr["mean_kl"]),
            "mean_domain_kl": float(np.mean(domain_vals)),
            "worst_domain_mean_kl": float(worst["mean_kl"]),
            "worst_domain": worst["domain"],
            "ppl_ratio_controlled": float(allr["ppl_ratio"]),
            "top1_controlled": float(allr["top1"]),
            "evidence": "MEASURED PR40 controlled IQ3_XXS-core teacher-forced surrogate; not integrated codec/autoregressive/full-BF16 evidence",
        }
    ppl = {
        "bf16_exact": (4.4655, 7.4901, "MEASURED Phase2 WikiText surrogate baseline; BF16 validation/heldout"),
        "scalar_lloyd1_rms": (4.5926, 7.7626, "MEASURED Phase2 WikiText surrogate BF16-row replacement; numerical quality only"),
        "scalar_lloyd2_rms": (4.5161, 7.5805, "MEASURED Phase2 WikiText surrogate BF16-row replacement; numerical quality only"),
        "gguf_iq4_nl": (4.4142, None, "MEASURED Phase2 existing IQ4_NL shard validation only; difference vs BF16 is within noise"),
    }
    for k, (vp, hp, ev) in ppl.items():
        out.setdefault(k, {})["validation_ppl_wikitext"] = vp
        out[k]["heldout_ppl_wikitext"] = hp
        if "evidence" in out[k]:
            out[k]["evidence"] += "; " + ev
        else:
            out[k]["evidence"] = ev
    return out


def compose_embedding(decoded: np.ndarray, ids: np.ndarray, row_matrix: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(ids, row_matrix.reshape(-1)).reshape(row_matrix.shape)
    return decoded[pos].reshape(row_matrix.shape[0], HEADS * 128).astype(np.float32)


def evaluate_functional(decoded: np.ndarray, rows: dict, seqs: list[dict], weights: dict) -> dict:
    ids = rows["ids"]
    masks = unseen_masks(seqs)
    vals = {"validation": {"all": [], "majority_unseen": {}}, "calibration": {"all": []}}
    domains = {}
    exact_cache = {}
    for s in seqs:
        exact_emb = torch.from_numpy(s["embedding"].astype(np.float32))
        hidden = torch.from_numpy(s["hidden"].astype(np.float32))
        exact = decomposed_ple_forward(exact_emb, hidden, weights)
        exact_cache[s["index"]] = exact
    for s in seqs:
        emb = torch.from_numpy(compose_embedding(decoded, ids, s["rows"]))
        hidden = torch.from_numpy(s["hidden"].astype(np.float32))
        q = decomposed_ple_forward(emb, hidden, weights)
        m = compare_forward(q, exact_cache[s["index"]])
        out = m["output_rel"]
        split = s["split"]
        vals[split]["all"].extend(out.tolist())
        dm = domains.setdefault((split, s["domain"]), [])
        dm.extend(out.tolist())
        if split == "validation":
            key = s["domain"]
            vals["validation"]["majority_unseen"].setdefault(key, [])
            vals["validation"]["majority_unseen"][key].extend(out[masks[s["index"]]["majority"]].tolist())
    unseen_vals = []
    for domain, arr in vals["validation"]["majority_unseen"].items():
        unseen_vals.extend(arr)
    worst_domain, worst_vals = max(((d, v) for (sp, d), v in domains.items() if sp == "validation"), key=lambda kv: float(np.mean(kv[1])))
    out = {
        "validation_output_mean": float(np.mean(vals["validation"]["all"])),
        "validation_output_p90": float(np.percentile(vals["validation"]["all"], 90)),
        "validation_majority_unseen_output_mean": float(np.mean(unseen_vals)),
        "validation_worst_domain": worst_domain,
        "validation_worst_domain_output_mean": float(np.mean(worst_vals)),
        "calibration_output_mean": float(np.mean(vals["calibration"]["all"])),
    }
    for (split, domain), arr in sorted(domains.items()):
        if split == "validation":
            out[f"validation_domain_{domain}_output_mean"] = float(np.mean(arr))
    return out


def measure_decode_latency(name: str, payload: np.ndarray, heads: np.ndarray) -> float:
    rng = np.random.default_rng(20261210)
    sel = np.sort(rng.choice(len(payload), size=min(256, len(payload)), replace=False))
    sub = payload[sel].copy()
    hs = heads[sel].copy()
    decode_rows(name, sub[:8], hs[:8])
    t0 = time.perf_counter()
    decode_rows(name, sub, hs)
    return (time.perf_counter() - t0) * 1e9 / len(sub)


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    specs = codec_specs()
    downstream = downstream_evidence()
    external_sizes = external_gguf_sizes()
    out_rows = []
    audit = {"rows": int(len(rows["ids"])), "formats": {}, "evidence_boundary": "bounded unique real teacher rows; full-table sizes are exact layout projections, not existing full files"}
    positions = np.arange(len(rows["ids"]), dtype=np.int64)
    for name in ORDER:
        spec = specs[name]
        t0 = time.time()
        payload = encode_rows(name, rows["values"], rows["heads"], positions)
        decoded = decode_rows(name, payload, rows["heads"])
        encode_s = time.time() - t0
        row_rel = rel_l2_rows(rows["values"], decoded)
        fm = evaluate_functional(decoded, rows, seqs, weights)
        payload_list = [float(spec["payload"])] * HEADS
        metadata_list = [int(spec["metadata_per_head"])] * HEADS
        layout = generic_direct_layout(payload_list, metadata_list)
        lat = measure_decode_latency(name, payload, rows["heads"])
        ds = downstream.get(name, {})
        rec = {
            "codec": name,
            "family": spec["family"],
            "payload_bytes_per_row": spec["payload"],
            "metadata_bytes_per_head": spec["metadata_per_head"],
            "total_bytes_exact_direct_projection": layout["total_bytes"],
            "total_decimal_gb_exact_direct_projection": layout["total_decimal_gb"],
            "external_actual_gguf_bytes": external_sizes.get(name),
            "external_actual_gguf_minus_direct_projection_bytes": (external_sizes.get(name) - layout["total_bytes"]) if name in external_sizes else None,
            "row_rel_l2_mean": float(np.mean(row_rel)),
            "row_rel_l2_p90": float(np.percentile(row_rel, 90)),
            "row_rel_l2_max": float(np.max(row_rel)),
            **fm,
            "decode_ns_per_row_cpu_reference": lat,
            "mean_kl_controlled": ds.get("mean_kl"),
            "mean_domain_kl_controlled": ds.get("mean_domain_kl"),
            "worst_domain_mean_kl_controlled": ds.get("worst_domain_mean_kl"),
            "worst_kl_domain": ds.get("worst_domain"),
            "ppl_ratio_controlled": ds.get("ppl_ratio_controlled"),
            "top1_controlled": ds.get("top1_controlled"),
            "validation_ppl_wikitext": ds.get("validation_ppl_wikitext"),
            "heldout_ppl_wikitext": ds.get("heldout_ppl_wikitext"),
            "downstream_evidence": ds.get("evidence", "NOT_MEASURED; requires controlled Agent4 GPU evaluation"),
            "lookup_latency_evidence": "MEASURED CPU Python reference decode only; not production kernel or storage latency",
            "size_evidence": "ANALYTICAL exact direct-layout projection from fixed row width and per-head vocab sizes; external_actual_gguf_bytes is measured HF metadata where present; bounded payloads exist in experiment process only",
        }
        out_rows.append(rec)
        audit["formats"][name] = {"encode_wall_time_s": encode_s, "payload_shape": list(payload.shape), "decode_equal_selfcheck": bool(np.array_equal(decode_rows(name, payload[:16], rows["heads"][:16]), decoded[:16]))}
        print(json.dumps({"event": "phase12_quality_codec", "codec": name, "row_rel": rec["row_rel_l2_mean"], "out": rec["validation_output_mean"], "bytes": layout["total_bytes"]}, sort_keys=True))
    write_csv(OUT / "PLE_QUALITY_CURVE.csv", out_rows)
    json_dump(OUT / "QUALITY_CURVE_AUDIT.json", audit)
    print(json.dumps({"event": "phase12_quality_curve", "rows": len(out_rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
