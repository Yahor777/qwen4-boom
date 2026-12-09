#!/usr/bin/env python3
"""Run equal-byte projection-sensitive transform coding screen. CPU-only."""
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
sys.path.insert(0, str(ROOT / "src"))

from codec_lib import fit_codec, metadata_bytes, quantize_rows
from phase5_common import CACHE, LOCAL, REPO, RESULTS as P5_RESULTS, REVISION, WIDTH, load_ple_weights, ple_forward, scalar_rms_quantize_rows, sha256_file
from phase6_common import EMBED, HEADS, RESULTS, TOTAL_ROWS, bf16_round_np, head_rows, load_random_rows
from qwen4boom.hf_stream import HfStreamingCheckpoint
from run_compensation_screen import EPOCHS, LR, WEIGHT_DECAY, bf16_round_tensor, lowrank_correct, train_lowrank

ROW_PAYLOAD_BYTES = 18
RANK16_ADAPTER_BYTES = (2048 * 16 + 16 * 2048) * 2 + 64
SENSITIVE_COEFF_ADAPTER_BYTES = 16 * 2048 * 2 + 64  # v is already present as column 0 of the stored sensitivity transform


def relerr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(0, -2).norm(dim=-1) / (b.flatten(0, -2).norm(dim=-1) + 1e-20)


def summarize(vals: np.ndarray) -> dict:
    if len(vals) == 0:
        return {"positions": 0, "mean": None, "median": None, "p90": None, "max": None}
    return {"positions": int(len(vals)), "mean": float(np.mean(vals)), "median": float(np.median(vals)), "p90": float(np.percentile(vals, 90)), "max": float(np.max(vals))}


def scalar1_apply(embedding: torch.Tensor) -> torch.Tensor:
    sh = embedding.shape
    q = scalar_rms_quantize_rows(embedding.reshape(-1, WIDTH).numpy(), 1)
    return torch.from_numpy(q.reshape(sh)).float()


def codec_apply(embedding: torch.Tensor, codec: dict) -> torch.Tensor:
    sh = embedding.shape
    rows = embedding.numpy().reshape(-1, HEADS, WIDTH)
    out = np.empty_like(rows, dtype=np.float32)
    for h in range(HEADS):
        rec, _scale, _idx = quantize_rows(rows[:, h].copy(), h, codec)
        out[:, h] = rec
    return torch.from_numpy(out.reshape(sh)).float()


def sensitive_basis_from_codec(codec: dict) -> torch.Tensor:
    v = torch.zeros(EMBED, HEADS)
    for h, hc in enumerate(codec["heads"]):
        direction = torch.from_numpy(np.asarray(hc["matrix"][:, 0], dtype=np.float32))
        v[h * WIDTH:(h + 1) * WIDTH, h] = direction
    return bf16_round_tensor(v)


def train_frozen_subspace_lowrank(eq: torch.Tensor, et: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Train only the output coefficients for a fixed calibration-selected sensitive subspace."""
    v = bf16_round_tensor(v).detach()
    u = torch.zeros(HEADS, EMBED).requires_grad_()
    opt = torch.optim.Adam([u], lr=LR, weight_decay=WEIGHT_DECAY)
    hist = []
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        ec = lowrank_correct(eq, v, u)
        loss = (ec - et).pow(2).mean() / et.pow(2).mean().clamp_min(1e-20)
        loss.backward()
        opt.step()
        if epoch in (0, 1, 2, 10, 50, EPOCHS - 1):
            hist.append({"epoch": epoch, "loss": float(loss.detach())})
    return v, bf16_round_tensor(u), {"history": hist, "final_loss": float(loss.detach()), "deployment_dtype": "BF16", "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "subspace": "top1 sensitivity eigenvector per head, frozen during coefficient training"}


def clone_uniform(codec: dict, name: str) -> dict:
    import copy
    c = copy.deepcopy(codec)
    c["allocation"] = "uniform1"
    for hc in c["heads"]:
        hc["allocation"] = np.ones(WIDTH, dtype=np.uint8)
    c["method_name"] = name
    return c


def save_codec_params(codecs: dict[str, dict]) -> tuple[Path, str]:
    arrays = {}
    for name, codec in codecs.items():
        for h, hc in enumerate(codec["heads"]):
            for key in ("mean", "coef_mean", "matrix", "centers", "allocation", "importance"):
                arr = np.asarray(hc[key])
                if arr.dtype == np.float32 or arr.dtype == np.float64:
                    arr32 = arr.astype(np.float32)
                    arrays[f"{name}/h{h}/{key}_bf16bits"] = (arr32.view(np.uint32) >> 16).astype(np.uint16)
                    arrays[f"{name}/h{h}/{key}_shape"] = np.array(arr32.shape, dtype=np.int64)
                else:
                    arrays[f"{name}/h{h}/{key}"] = arr
    path = RESULTS / "TRANSFORM_CODEC_PARAMS.npz"
    np.savez(path, **arrays)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def accounting(codec: dict | None, adapter_bytes: int = 0) -> dict:
    rows_bytes = TOTAL_ROWS * ROW_PAYLOAD_BYTES
    meta = 64 if codec is None else metadata_bytes(codec)
    total = rows_bytes + meta + adapter_bytes
    out = {
        "row_payload_bytes": ROW_PAYLOAD_BYTES,
        "row_data_bytes": int(rows_bytes),
        "metadata_bytes": int(meta),
        "adapter_bytes": int(adapter_bytes),
        "total_bytes": int(total),
        "total_decimal_gb": float(total / 1e9),
        "bytes_per_row_effective": float(total / TOTAL_ROWS),
        "fits_2p9gb": bool(total <= 2_900_000_000),
    }
    if codec is not None:
        allocs = np.concatenate([hc["allocation"] for hc in codec["heads"]])
        for b in range(4):
            out[f"allocation_count_bit{b}"] = int((allocs == b).sum())
        out["zero_bit_dimension_fraction"] = float((allocs == 0).mean())
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    teacher_path = ROOT / "data/phase5/ple_compensation/teacher_activations_s256_all.npz"
    random_rows_path = ROOT / "data/phase6_random_rows.npz"
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    key = w["key_proj"].float().numpy()
    value = w["value_proj"].float().numpy()
    p = np.concatenate([key, value], axis=0)
    gram = p.T @ p
    gram_blocks = [gram[h * WIDTH:(h + 1) * WIDTH, h * WIDTH:(h + 1) * WIDTH] for h in range(HEADS)]

    _ids, random_rows = load_random_rows()
    rows_by_head = head_rows(random_rows)
    print(json.dumps({"event": "fitting_codecs", "rows_per_head": len(rows_by_head[0])}), flush=True)
    base_codecs = {}
    for transform in ("identity", "random", "pca", "sensitivity"):
        base_codecs[transform] = fit_codec(rows_by_head, gram_blocks, transform, "mixed0123")
        print(json.dumps({"event": "codec_fit", "transform": transform}), flush=True)

    codecs = {
        "original_centered_uniform": clone_uniform(base_codecs["identity"], "original_centered_uniform"),
        "random_orth_uniform": clone_uniform(base_codecs["random"], "random_orth_uniform"),
        "pca_uniform": clone_uniform(base_codecs["pca"], "pca_uniform"),
        "sensitivity_uniform": clone_uniform(base_codecs["sensitivity"], "sensitivity_uniform"),
        "original_centered_mixed": base_codecs["identity"],
        "random_orth_mixed": base_codecs["random"],
        "pca_mixed": base_codecs["pca"],
        "sensitivity_mixed": base_codecs["sensitivity"],
    }
    codec_path, codec_sha = save_codec_params(codecs)
    codec_diagnostics = {}
    for name, codec in codecs.items():
        errs = []
        for h, xr in enumerate(rows_by_head):
            hc = codec["heads"][h]
            zrt = (xr.astype(np.float32) - hc["mean"][None, :]) @ hc["matrix"]
            xrt = zrt @ hc["matrix"].T + hc["mean"][None, :]
            errs.append(np.linalg.norm(xrt - xr, axis=1) / (np.linalg.norm(xr, axis=1) + 1e-20))
        errs = np.concatenate(errs)
        codec_diagnostics[name] = {
            "deployment_bf16_roundtrip_rel_l2_mean": float(errs.mean()),
            "deployment_bf16_roundtrip_rel_l2_p99": float(np.percentile(errs, 99)),
            "deployment_bf16_roundtrip_rel_l2_max": float(errs.max()),
        }

    z = np.load(LOCAL / "teacher_activations_s256_all.npz")
    manifest = json.loads((P5_RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    domains = []
    split_items = {"calibration": [], "validation": []}
    for m in manifest["sequences_meta"]:
        if m["domain"] not in domains:
            domains.append(m["domain"])
        pfx = f"s{m['index']}"
        split_items[m["split"]].append({
            "domain": m["domain"],
            "rows": z[f"{pfx}_rows"],
            "embedding": torch.from_numpy(z[f"{pfx}_ple_embedding"]).float(),
            "hidden_r": torch.from_numpy(z[f"{pfx}_hidden_r"]).float(),
            "out": torch.from_numpy(z[f"{pfx}_ple_out"]).float(),
        })
    packed = {}
    for split, arr in split_items.items():
        arr = sorted(arr, key=lambda x: domains.index(x["domain"]))
        packed[split] = {
            "items": arr,
            "embedding": torch.stack([x["embedding"] for x in arr]),
            "hidden_r": torch.stack([x["hidden_r"] for x in arr]),
            "out": torch.stack([x["out"] for x in arr]),
        }

    # Calibration/validation membership strata are measurement-only, never fitting input.
    cal_rows_union = set()
    cal_counts = {}
    val_counts = {}
    val_rows_union = set()
    for item in packed["calibration"]["items"]:
        rows, counts = np.unique(item["rows"], return_counts=True)
        cal_rows_union.update(int(x) for x in rows)
        for r, c in zip(rows.tolist(), counts.tolist()):
            cal_counts[int(r)] = cal_counts.get(int(r), 0) + int(c)
    for item in packed["validation"]["items"]:
        rows, counts = np.unique(item["rows"], return_counts=True)
        val_rows_union.update(int(x) for x in rows)
        for r, c in zip(rows.tolist(), counts.tolist()):
            val_counts[int(r)] = val_counts.get(int(r), 0) + int(c)

    quantized = {split: {"scalar1": scalar1_apply(packed[split]["embedding"])} for split in packed}
    for name, codec in codecs.items():
        for split in packed:
            with torch.no_grad():
                quantized[split][name] = codec_apply(packed[split]["embedding"], codec)
        print(json.dumps({"event": "quantized", "method": name}), flush=True)

    methods = {"scalar1": {"adapter": None}, **{name: {"adapter": None} for name in codecs}}

    # Frozen PR #19 rank16 row adapter is mandatory control. Prefer the exported artifact;
    # if export is still running/failed, retrain with the same fixed calibration-only protocol.
    adapter_path = RESULTS / "PHASE5_FROZEN_ADAPTERS_BF16.npz"
    if adapter_path.exists():
        az = np.load(adapter_path)
        def bf16_arr(a):
            return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32).copy())
        v_row = bf16_arr(az["embed_lowrank16_row/v"]).float()
        u_row = bf16_arr(az["embed_lowrank16_row/u"]).float()
        adapter_source = "exported_frozen_pr19_reproduction"
    else:
        v_row, u_row, _tr = train_lowrank(quantized["calibration"]["scalar1"], packed["calibration"]["embedding"], packed["calibration"]["hidden_r"], packed["calibration"]["out"], w, "row")
        adapter_source = "retrained_fixed_protocol_fallback"
    methods["scalar1_plus_rank16_rowfrozen"] = {"adapter": (v_row, u_row), "base": "scalar1", "adapter_bytes": RANK16_ADAPTER_BYTES}

    # Predeclared compact residual correction test for the sensitivity-aware mixed codec.
    v_sm, u_sm, tr_sm = train_lowrank(quantized["calibration"]["sensitivity_mixed"], packed["calibration"]["embedding"], packed["calibration"]["hidden_r"], packed["calibration"]["out"], w, "row")
    methods["sensitivity_mixed_plus_rank16_row"] = {"adapter": (v_sm, u_sm), "base": "sensitivity_mixed", "adapter_bytes": RANK16_ADAPTER_BYTES}

    # Compact corrections constrained to the top sensitive direction of each head.
    # The subspace is fixed before training; only the 16x2048 coefficient matrix is fitted on calibration.
    sensitive_v = sensitive_basis_from_codec(codecs["sensitivity_mixed"])
    sensitive_training = {}
    for base in ("scalar1", "sensitivity_mixed"):
        v_sd, u_sd, tr_sd = train_frozen_subspace_lowrank(quantized["calibration"][base], packed["calibration"]["embedding"], sensitive_v)
        sensitive_training[base] = tr_sd
        sensitive_adapter_bytes = SENSITIVE_COEFF_ADAPTER_BYTES if base == "sensitivity_mixed" else RANK16_ADAPTER_BYTES
        methods[f"{base}_plus_sensitive_rank1perhead"] = {"adapter": (v_sd, u_sd), "base": base, "adapter_bytes": sensitive_adapter_bytes}

    # Evaluate all methods under the same bounded teacher harness.
    domain_rows = []
    position_rows = []
    method_summaries = {}
    random_id_set = {int(x) for x in _ids.tolist()}
    random_overlap = {
        "calibration_union_overlap_count": len(random_id_set & cal_rows_union),
        "validation_union_overlap_count": len(random_id_set & val_rows_union),
        "validation_union_overlap_fraction_of_random_sample": len(random_id_set & val_rows_union) / len(random_id_set),
        "selection_rule": "deterministic stratified uniform row IDs, independent of calibration/validation membership; overlap is measured, not filtered",
    }
    audit = {"evidence": "MEASURED(bounded local functional screen)", "validation_used_for_fitting": False, "pinned_model": REPO, "pinned_revision": REVISION, "teacher_archive": str(teacher_path.relative_to(ROOT)), "teacher_archive_sha256": sha256_file(teacher_path), "random_rows_artifact": str(random_rows_path.relative_to(ROOT)), "random_rows_artifact_sha256": sha256_file(random_rows_path), "codec_random_rows": {"seed": 20261210, "rows_per_head": len(rows_by_head[0]), **random_overlap}, "codec_diagnostics": codec_diagnostics, "adapter_source": adapter_source, "sensitivity_mixed_adapter_training": tr_sm, "sensitive_subspace_adapter_training": sensitive_training, "methods": {}}
    for method, rec in methods.items():
        base_method = rec.get("base", method if method in quantized["validation"] else "scalar1")
        codec = codecs.get(base_method)
        adapter_bytes = int(rec.get("adapter_bytes", 0))
        acc = accounting(codec, adapter_bytes)
        audit["methods"][method] = acc
        for split in ("calibration", "validation"):
            if base_method == "scalar1":
                eq = quantized[split]["scalar1"]
            else:
                eq = quantized[split][base_method]
            if rec.get("adapter") is not None:
                v, u = rec["adapter"]
                eq = lowrank_correct(eq, v, u)
            with torch.no_grad():
                _k, _v, out = ple_forward(eq, packed[split]["hidden_r"], w)
            errs = relerr(out, packed[split]["out"]).reshape(len(domains), -1).numpy()
            input_errs = relerr(eq, packed[split]["embedding"]).reshape(len(domains), -1).numpy()
            for di, domain in enumerate(domains):
                item = packed[split]["items"][di]
                rows = item["rows"]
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
                    in_vals = input_errs[di][mask]
                    summary = summarize(vals)
                    summary["input_mean"] = float(np.mean(in_vals)) if len(in_vals) else None
                    domain_rows.append({"method": method, "split": split, "domain": domain, "stratum": stratum, **summary, **acc})
                if split == "validation":
                    for pos in range(len(rows)):
                        position_rows.append({
                            "method": method,
                            "domain": domain,
                            "position": pos,
                            "seen_row_fraction_calibration_union": float(seen_frac[pos]),
                            "any_validation_singleton_row": bool(singleton.any(axis=1)[pos]),
                            "any_probe_singleton_row": bool(probe_singleton.any(axis=1)[pos]),
                            "ple_input_rel_l2": float(input_errs[di, pos]),
                            "ple_output_rel_l2": float(errs[di, pos]),
                        })
        print(json.dumps({"event": "evaluated", "method": method}), flush=True)

    def aggregate(method: str, stratum: str) -> dict:
        vals = [r for r in domain_rows if r["method"] == method and r["split"] == "validation" and r["stratum"] == stratum]
        return {
            "mean": sum(float(r["mean"]) for r in vals) / len(vals),
            "input_mean": sum(float(r["input_mean"]) for r in vals) / len(vals),
            "worst_domain_mean": max(float(r["mean"]) for r in vals),
            "worst_domain_p90": max(float(r["p90"]) for r in vals),
        }

    pareto = []
    for method in methods:
        allv = aggregate(method, "all")
        single = aggregate(method, "any_probe_singleton")
        unseen = aggregate(method, "majority_unseen_union")
        pos = [float(r["ple_output_rel_l2"]) for r in position_rows if r["method"] == method]
        row = {
            "method": method,
            **audit["methods"][method],
            "validation_input_mean": allv["input_mean"],
            "validation_mean": allv["mean"],
            "validation_worst_domain_mean": allv["worst_domain_mean"],
            "validation_worst_domain_p90": allv["worst_domain_p90"],
            "validation_max_position": max(pos),
            "validation_probe_singleton_mean": single["mean"],
            "validation_majority_unseen_mean": unseen["mean"],
            "gate_20pct_vs_rank16": bool(allv["mean"] <= 0.3186304 and allv["worst_domain_mean"] <= 0.423980 and max(pos) <= 0.638008),
        }
        pareto.append(row)

    write_csv(RESULTS / "DOMAIN_RESULTS.csv", domain_rows)
    write_csv(RESULTS / "POSITION_RESULTS.csv", position_rows)
    write_csv(RESULTS / "SENSITIVITY_PARETO.csv", pareto)

    physical = {
        "evidence": "PROJECTED(exact full-table accounting) + MEASURED(serialized metadata artifact size)",
        "row_payload_formula": "2 bytes BF16 scale + exactly 128 fixed-width bitpacked scalar index bits = 18 bytes/row",
        "random_access": "fixed-length row payload; byte offset row_id*18; head is resolved through the stored 16-entry row-range table; no neighbouring rows or whole-table decompression required; unaligned reads are required because 18 is not machine-word aligned",
        "codec_params_artifact": str(codec_path.relative_to(ROOT)),
        "codec_params_artifact_sha256": codec_sha,
        "codec_params_artifact_bytes": codec_path.stat().st_size,
        "methods": audit["methods"],
    }
    (RESULTS / "PHYSICAL_ACCOUNTING.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n")
    audit["runtime"] = {"wall_time_s": time.time() - t0, "cuda_visible_devices": "", "peak_rss_bytes_linux_ru_maxrss": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
    (RESULTS / "TRAINING_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "phase6_transform_screen_complete", "wall_time_s": time.time() - t0, "methods": len(methods), "domain_rows": len(domain_rows)}), flush=True)


if __name__ == "__main__":
    main()
