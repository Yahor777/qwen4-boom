#!/usr/bin/env python3
"""Measure CP/Trellis local and functional quality on bounded real Qwen4 PLE rows."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from phase13_common import HEADS, OUT, P12_RESEARCH, ROOT, WIDTH, cp_payload_bytes, generic_direct_layout, json_dump, load_all, rel_l2_rows, write_csv
from cp_trellis import (
    convert_bf16_cp_payload_to_log8,
    decode_cp_rows_native,
    encode_cp_rows_native,
    load_hyb_lut,
    normalized_rows,
    step_bits_for_bpp,
)
from phase11_common import compare_forward, unseen_masks
from phase9_common import decomposed_ple_forward


def payload_sha(payload: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(payload, dtype=np.uint8).tobytes()).hexdigest()


def compose_embedding(decoded: np.ndarray, ids: np.ndarray, row_matrix: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(ids, row_matrix.reshape(-1)).reshape(row_matrix.shape)
    return decoded[pos].reshape(row_matrix.shape[0], HEADS * WIDTH).astype(np.float32)


def exact_forward_cache(seqs: list[dict], weights: dict) -> dict:
    out = {}
    for s in seqs:
        exact_emb = torch.from_numpy(s["embedding"].astype(np.float32))
        hidden = torch.from_numpy(s["hidden"].astype(np.float32))
        out[s["index"]] = decomposed_ple_forward(exact_emb, hidden, weights)
    return out


def evaluate_functional(decoded: np.ndarray, rows: dict, seqs: list[dict], weights: dict, exact_cache: dict) -> dict:
    ids = rows["ids"]
    masks = unseen_masks(seqs)
    vals = {"validation": {"all": [], "majority_unseen": {}}, "calibration": {"all": []}}
    domains = {}
    component_stats = {"key": [], "value": [], "gate": [], "gated": []}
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
            component_stats["key"].extend(m["key_rel"].tolist())
            component_stats["value"].extend(m["value_rel"].tolist())
            component_stats["gate"].extend(m["gate_abs"].tolist())
            component_stats["gated"].extend(m["gated_rel"].tolist())
    unseen_vals = []
    for arr in vals["validation"]["majority_unseen"].values():
        unseen_vals.extend(arr)
    worst_domain, worst_vals = max(((d, v) for (sp, d), v in domains.items() if sp == "validation"), key=lambda kv: float(np.mean(kv[1])))
    out = {
        "validation_output_mean": float(np.mean(vals["validation"]["all"])),
        "validation_output_p90": float(np.percentile(vals["validation"]["all"], 90)),
        "validation_majority_unseen_output_mean": float(np.mean(unseen_vals)),
        "validation_worst_domain": worst_domain,
        "validation_worst_domain_output_mean": float(np.mean(worst_vals)),
        "calibration_output_mean": float(np.mean(vals["calibration"]["all"])),
        "validation_key_rel_mean": float(np.mean(component_stats["key"])),
        "validation_value_rel_mean": float(np.mean(component_stats["value"])),
        "validation_gate_abs_mean": float(np.mean(component_stats["gate"])),
        "validation_gated_rel_mean": float(np.mean(component_stats["gated"])),
    }
    for (split, domain), arr in sorted(domains.items()):
        if split == "validation":
            out[f"validation_domain_{domain}_output_mean"] = float(np.mean(arr))
    return out


def cp_layout(payload_bytes: int) -> dict:
    # The shared program is the stored 512x2 float32 k-means table (4096 bytes).
    # The expanded 65536x2 table is deterministically generated at runtime and is
    # not serialized. Assign that shared table once to head zero.
    return generic_direct_layout([float(payload_bytes)] * HEADS, [4096] + [0] * (HEADS - 1))


def gaussian_source_stats(values: np.ndarray) -> dict:
    z, norms = normalized_rows(values)
    x = z.reshape(-1).astype(np.float64)
    centered = x - x.mean()
    return {
        "normalized_coordinate_mean": float(x.mean()),
        "normalized_coordinate_std": float(x.std()),
        "normalized_coordinate_abs_mean": float(np.abs(x).mean()),
        "normalized_coordinate_skew": float(np.mean(centered**3) / (np.mean(centered * centered) ** 1.5)),
        "normalized_coordinate_excess_kurtosis": float(np.mean(centered**4) / (np.mean(centered * centered) ** 2) - 3.0),
        "row_norm_mean": float(np.mean(norms)),
        "row_norm_p10": float(np.percentile(norms, 10)),
        "row_norm_p90": float(np.percentile(norms, 90)),
        "adjacent_coordinate_correlation": float(np.corrcoef(z[:, :-1].reshape(-1), z[:, 1:].reshape(-1))[0, 1]),
    }


def load_or_encode(values: np.ndarray, lut: np.ndarray, bpp: float) -> tuple[np.ndarray, float, bool]:
    path = OUT / f"cp{str(bpp).replace('.', 'p')}_bf16_payload.npy"
    if path.exists():
        return np.load(path), 0.0, True
    payload, elapsed = encode_cp_rows_native(values, lut, bpp, "bf16", ROOT, threads=8)
    np.save(path, payload)
    return payload, elapsed, False


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    centers, lut = load_hyb_lut()
    exact_cache = exact_forward_cache(seqs, weights)
    stats = gaussian_source_stats(rows["values"])
    json_dump(OUT / "CP_SOURCE_STATS.json", stats)

    records = []
    audit = {
        "evidence_boundary": "bounded unique real BF16 rows seen in teacher activations; full-table sizes are exact direct-layout projections, not existing full files",
        "rows": int(len(rows["ids"])),
        "width": WIDTH,
        "trellis": {"L": 16, "V": 2, "codebook_entries": 512, "tail_biting": "two-pass QTIP approximation", "rotation": "none"},
        "source_stats": stats,
        "variants": {},
    }
    for bpp in (1.0, 1.5, 2.0):
        payload_bf16, encode_s, cache_hit = load_or_encode(rows["values"], lut, bpp)
        variants = [("bf16", payload_bf16)]
        variants.append(("log8", convert_bf16_cp_payload_to_log8(payload_bf16, bpp)))
        for scale_format, payload in variants:
            t0 = time.perf_counter()
            decoded = decode_cp_rows_native(payload, lut, bpp, scale_format, ROOT)
            decode_elapsed = time.perf_counter() - t0
            row_rel = rel_l2_rows(rows["values"], decoded)
            fm = evaluate_functional(decoded, rows, seqs, weights, exact_cache)
            row_bytes = cp_payload_bytes(bpp, 2 if scale_format == "bf16" else 1)
            layout = cp_layout(row_bytes)
            name = f"cp{str(bpp).replace('.', 'p')}_{scale_format}"
            rec = {
                "codec": name,
                "family": "conditional_program_gaussian_hyb_trellis",
                "bits_per_value_code": bpp,
                "scale_format": scale_format,
                "payload_bytes_per_row": row_bytes,
                "total_bytes_exact_direct_projection": layout["total_bytes"],
                "total_decimal_gb_exact_direct_projection": layout["total_decimal_gb"],
                "row_rel_l2_mean": float(np.mean(row_rel)),
                "row_rel_l2_p90": float(np.percentile(row_rel, 90)),
                "row_rel_l2_max": float(np.max(row_rel)),
                **fm,
                "encode_rows_per_s_bounded_native8": (len(rows["values"]) / encode_s) if encode_s > 0 else None,
                "encode_wall_time_s_bounded": encode_s,
                "encode_cache_hit": cache_hit,
                "decode_rows_per_s_native_batch": len(rows["values"]) / decode_elapsed,
                "payload_sha256_bounded": payload_sha(payload),
                "size_evidence": "ANALYTICAL exact direct-layout projection; includes row payload and shared 4096-byte stored kmeans program, but no production container header beyond generic alignment",
                "quality_evidence": "MEASURED bounded local row and exact-operator functional validation; downstream KLD/PPL NOT_MEASURED",
            }
            records.append(rec)
            audit["variants"][name] = {
                "payload_shape": list(payload.shape),
                "payload_sha256_bounded": rec["payload_sha256_bounded"],
                "step_bits": step_bits_for_bpp(bpp),
                "code_bytes": row_bytes - (2 if scale_format == "bf16" else 1),
                "scale_bytes": 2 if scale_format == "bf16" else 1,
            }
            print(json.dumps({"event": "phase13_cp_variant", "codec": name, "row_rel": rec["row_rel_l2_mean"], "out": rec["validation_output_mean"], "bytes": layout["total_bytes"]}, sort_keys=True))

    # Copy nearest Phase12 controls into the same CSV for direct comparison. These
    # rows retain their original evidence labels and are not newly remeasured here.
    control_rows = list(csv.DictReader((P12_RESEARCH / "PLE_QUALITY_CURVE.csv").open()))
    wanted = {"pvq17_m17", "scalar_lloyd1_rms", "pvq33_h33", "scalar_lloyd2_rms"}
    for old in control_rows:
        if old["codec"] not in wanted:
            continue
        rec = {k: (float(v) if isinstance(v, str) and v and v.replace(".", "", 1).replace("-", "", 1).isdigit() else v) for k, v in old.items()}
        rec["family"] = "phase12_reference_control"
        rec["quality_evidence"] = "MEASURED Phase12 bounded functional validation copied for comparison; downstream KLD/PPL status unchanged"
        records.append(rec)

    write_csv(OUT / "CP_TRELLIS_PARETO.csv", records)
    write_csv(OUT / "CP_TRELLIS_PARETO_RAW.csv", [r for r in records if str(r.get("family")) == "conditional_program_gaussian_hyb_trellis"])
    json_dump(OUT / "CP_TRELLIS_AUDIT.json", audit)
    print(json.dumps({"event": "phase13_cp_pareto_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
