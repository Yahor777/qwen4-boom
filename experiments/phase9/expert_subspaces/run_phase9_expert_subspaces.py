#!/usr/bin/env python3
"""Phase 9 shared input-subspace oracle and bounded low-bit controls.

CPU-only bounded screen.  Shared-basis projection rows are oracle/diagnostic
measurements, not deployable models.  Calibration fits all bases/scales;
validation/test are evaluation only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))

from phase6_core import load_layer_activation, routing_probs  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402

REPO_ID = p8.REPO_ID
REVISION = p8.REVISION
LAYERS = [0, 10, 20, 39]
RANKS = [128, 256, 320, 352, 384, 512, 578, 663, 768, 833, 1024, 1488, 1536]
KEY_RESIDUAL_RANKS = [352, 578, 833, 1488]
MAX_RANK = max(RANKS)
BUDGET_BYTES = 3_663_334_656
EXPERT_PARAMS = 3 * 2048 * 512
TOTAL_EXPERT_PARAMS = 40 * 256 * EXPERT_PARAMS
DOMAINS = ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]
EVIDENCE = "MEASURED_ORACLE_SURROGATE_CAPTURE_NOT_DEPLOYABLE"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_or_nan(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def quantiles(x: np.ndarray) -> tuple[float, float, float, float]:
    if len(x) == 0:
        return (float("nan"),) * 4
    return tuple(float(v) for v in (np.mean(x), np.quantile(x, 0.5), np.quantile(x, 0.9), np.quantile(x, 0.99)))


def rel_rows(pred: torch.Tensor, ref: torch.Tensor) -> np.ndarray:
    return ((pred - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)).numpy().astype(np.float64)


def covariance_eigh(x: torch.Tensor, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = x[torch.tensor(rows, dtype=torch.long)].numpy().astype(np.float64)
    C = (X.T @ X) / max(len(rows), 1)
    C = (C + C.T) * 0.5
    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    return np.maximum(eigvals[order], 0.0), eigvecs[:, order].copy()


def spectrum_stats(eigvals: np.ndarray) -> dict:
    total = float(np.sum(eigvals))
    sq = float(np.sum(eigvals * eigvals))
    cum = np.cumsum(eigvals) / max(total, 1e-300)
    out = {
        "total_energy": total,
        "effective_rank": float(total * total / max(sq, 1e-300)),
    }
    for frac in [0.5, 0.9, 0.95, 0.99]:
        out[f"rank{int(frac * 100)}"] = int(np.searchsorted(cum, frac) + 1)
    return out


def random_orthogonal(dim: int, rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, rank)), mode="reduced")
    return q


def functional_diag_basis(x: torch.Tensor, rows: np.ndarray, weights: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Diagonal functional-weight heuristic basis, orthonormal in the original input space."""
    importance = np.zeros(2048, dtype=np.float64)
    for gate, up in weights:
        importance += np.sum(gate.astype(np.float64) ** 2, axis=0)
        importance += np.sum(up.astype(np.float64) ** 2, axis=0)
    scale = np.sqrt(importance / max(float(np.mean(importance)), 1e-300))
    scale = np.maximum(scale, 1e-6)
    X = x[torch.tensor(rows, dtype=torch.long)].numpy().astype(np.float64) * scale
    C = (X.T @ X) / max(len(rows), 1)
    _s, V = np.linalg.eigh(C)
    V = V[:, ::-1]
    B = V / scale[:, None]
    q, _ = np.linalg.qr(B[:, :MAX_RANK], mode="reduced")
    return q.astype(np.float64)


def nominal_shared_bytes(rank: int, b_gu: float, b_down: float) -> int:
    return int(
        40 * 2048 * rank * 2
        + 40 * 256 * 2 * 512 * rank * b_gu / 8
        + 40 * 256 * 2048 * 512 * b_down / 8
    )


def conservative_scale_bytes() -> int:
    # FP32 per-output-row scales for gate/up rows (2*512) and down rows (2048), all experts/layers.
    return int(40 * 256 * 4 * (2 * 512 + 2048))


def asymmetric_budget_rows() -> list[dict]:
    rows = []
    configs = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]
    scale_bytes = conservative_scale_bytes()
    for b_gu, b_down in configs:
        feasible_nominal = []
        feasible_conservative = []
        for r in range(1, 2049):
            nom = nominal_shared_bytes(r, b_gu, b_down)
            if nom <= BUDGET_BYTES:
                feasible_nominal.append(r)
            if nom + scale_bytes <= BUDGET_BYTES:
                feasible_conservative.append(r)
        for r in RANKS:
            nom = nominal_shared_bytes(r, b_gu, b_down)
            rows.append({
                "gate_up_bits": b_gu,
                "down_bits": b_down,
                "rank": r,
                "nominal_bytes_before_metadata": nom,
                "nominal_gb": nom / 1e9,
                "row_scale_bytes_fp32": scale_bytes,
                "conservative_bytes_with_row_scales": nom + scale_bytes,
                "conservative_gb": (nom + scale_bytes) / 1e9,
                "nominal_feasible": nom <= BUDGET_BYTES,
                "conservative_feasible": nom + scale_bytes <= BUDGET_BYTES,
                "max_nominal_rank": max(feasible_nominal) if feasible_nominal else 0,
                "max_conservative_rank": max(feasible_conservative) if feasible_conservative else 0,
                "bpw_nominal": nom * 8 / TOTAL_EXPERT_PARAMS,
                "budget_bytes": BUDGET_BYTES,
                "evidence_type": "ANALYTICAL_ACCOUNTING",
            })
    return rows


def resolve_inputs(dump: Path, args):
    manifest = {}
    manifest_path = dump / "capture_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    if args.corpus is not None:
        corpus_path = Path(args.corpus).expanduser()
    elif (dump / "capture_corpus.txt").exists():
        corpus_path = dump / "capture_corpus.txt"
    elif manifest.get("corpus_path") and Path(manifest["corpus_path"]).expanduser().exists():
        corpus_path = Path(manifest["corpus_path"]).expanduser()
    else:
        corpus_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt"
    if args.domain_labels is not None:
        labels_path = Path(args.domain_labels).expanduser()
    elif (dump / "capture_corpus.txt.domains").exists():
        labels_path = dump / "capture_corpus.txt.domains"
    elif manifest.get("domain_labels_path") and Path(manifest["domain_labels_path"]).expanduser().exists():
        labels_path = Path(manifest["domain_labels_path"]).expanduser()
    else:
        labels_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt.domains"
    if args.tokenizer is not None:
        tokenizer_path = Path(args.tokenizer).expanduser()
    elif (dump / "capture_tokenizer.json").exists():
        tokenizer_path = dump / "capture_tokenizer.json"
    else:
        ck = HfStreamingCheckpoint(REPO_ID, REVISION, args.hf_cache)
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    corpus_sha = sha(corpus_path.read_bytes())
    labels_sha = sha(labels_path.read_bytes())
    if manifest.get("corpus_sha256") and manifest["corpus_sha256"] != corpus_sha:
        raise RuntimeError("capture corpus hash mismatch")
    if manifest.get("domain_labels_sha256") and manifest["domain_labels_sha256"] != labels_sha:
        raise RuntimeError("capture domain-label hash mismatch")
    return corpus_path, labels_path, tokenizer_path, corpus_sha, labels_sha, manifest


def eval_expert_projection(
    xe: torch.Tensor,
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    basis: np.ndarray,
    ranks: list[int],
    down_basis: np.ndarray | None = None,
) -> dict:
    """Evaluate exact and projected nonlinear SwiGLU outputs for fixed input rows."""
    gt = torch.tensor(gate, dtype=torch.float32)
    ut = torch.tensor(up, dtype=torch.float32)
    dt = torch.tensor(down, dtype=torch.float32)
    g0 = xe @ gt.T
    u0 = xe @ ut.T
    h0 = torch.nn.functional.silu(g0) * u0
    y0 = h0 @ dt.T
    B = torch.tensor(basis[:, : min(MAX_RANK, basis.shape[1])].copy(), dtype=torch.float32)
    zmax = xe @ B
    ag = gt @ B
    au = ut @ B
    xnorm = xe.norm(dim=1).clamp_min(1e-20)
    out = {"exact": {"g": g0, "u": u0, "h": h0, "y": y0}, "variants": {}}
    variants = ["joint_gate_up", "gate_only", "up_only"]
    if down_basis is not None:
        variants.append("down_only_intermediate")
    for variant in variants:
        out["variants"][variant] = {}
    for r in ranks:
        rr = min(r, B.shape[1])
        zr = zmax[:, :rr]
        gp = zr @ ag[:, :rr].T
        upr = zr @ au[:, :rr].T
        xrec = (zr @ B[:, :rr].T - xe).norm(dim=1) / xnorm
        for variant in variants:
            if variant == "joint_gate_up":
                gq, uq, hq = gp, upr, torch.nn.functional.silu(gp) * upr
            elif variant == "gate_only":
                gq, uq, hq = gp, u0, torch.nn.functional.silu(gp) * u0
            elif variant == "up_only":
                gq, uq, hq = g0, upr, torch.nn.functional.silu(g0) * upr
            else:
                if r > 512:
                    continue
                Db = torch.tensor(down_basis[:, :r].copy(), dtype=torch.float32)
                hz = h0 @ Db
                hq = hz @ Db.T
                gq, uq = g0, u0
            yq = hq @ dt.T
            # down_only_intermediate never projects the input, so its input loss
            # is exactly zero rather than the shared-basis reconstruction error.
            xrel = torch.zeros_like(xrec) if variant == "down_only_intermediate" else xrec
            metrics = {
                "g_rel": rel_rows(gq, g0),
                "u_rel": rel_rows(uq, u0),
                "sign_flip": ((gq * g0) < 0).float().mean(dim=1).numpy().astype(np.float64),
                "h_rel": rel_rows(hq, h0),
                "y_rel": rel_rows(yq, y0),
                "x_rel": xrel.numpy().astype(np.float64),
            }
            if variant == "joint_gate_up":
                # Residual/correction diagnostics need the projected output.  Other
                # large intermediate tensors are deliberately not retained per rank.
                metrics["y"] = yq
            out["variants"][variant][r] = metrics
    return out


def main() -> None:
    start_time = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--domain-labels", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/phase9/expert_subspaces"))
    ap.add_argument("--max-expert-slots", type=int, default=768, help="per split cap for expensive nonlinear evaluation; 0 disables cap")
    args = ap.parse_args()

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dump = Path(args.activation_dump).expanduser()
    corpus_path, labels_path, tokenizer_path, corpus_sha, labels_sha, manifest = resolve_inputs(dump, args)
    ck = HfStreamingCheckpoint(REPO_ID, REVISION, args.hf_cache)

    rows0, _ids0 = load_layer_activation(dump, 0)
    doc_ids, row_domain, docs, hf_tokens, document_hash, domain_hash = p8.exact_document_map(
        len(rows0), corpus_path, tokenizer_path, labels_path
    )
    assignment, rows_by_split, domain_details, excluded_chunk_starts, split_meta = p8.document_splits(doc_ids, row_domain, len(rows0))
    split_counts = {k: len(v) for k, v in rows_by_split.items()}
    print("split", split_counts, split_meta, flush=True)

    budget_rows = asymmetric_budget_rows()
    write_csv(
        outdir / "ASYMMETRIC_RATE_BUDGET.csv",
        budget_rows,
        ["gate_up_bits", "down_bits", "rank", "nominal_bytes_before_metadata", "nominal_gb", "row_scale_bytes_fp32", "conservative_bytes_with_row_scales", "conservative_gb", "nominal_feasible", "conservative_feasible", "max_nominal_rank", "max_conservative_rank", "bpw_nominal", "budget_bytes", "evidence_type"],
    )

    oracle_rows: list[dict] = []
    spectra_rows: list[dict] = []
    mixture_rows: list[dict] = []
    compensation_rows: list[dict] = []
    lowbit_rows: list[dict] = []
    input_eigs = np.zeros((len(LAYERS), 2048), dtype=np.float64)
    expert_eigs = np.zeros((len(LAYERS), 4, 2048), dtype=np.float64)
    domain_eigs = np.zeros((len(LAYERS), len(DOMAINS), 2048), dtype=np.float64)
    meta_layers, meta_experts, meta_classes = [], [], []
    weight_hashes = {}
    selection_details = {}
    compact_residuals = []

    for layer in LAYERS:
        print(f"layer {layer}: loading", flush=True)
        x, ids = load_layer_activation(dump, layer)
        router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
        router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
        probs = routing_probs(x, ids, router)
        selected, classes, sel_details = p8.choose_experts(ids, rows_by_split["calibration"], row_domain)
        selection_details[str(layer)] = sel_details
        for expert in selected:
            meta_layers.append(layer)
            meta_experts.append(expert)
            meta_classes.append(classes[expert])
        print(f"layer {layer}: selected {selected}", flush=True)

        cal_rows = np.asarray(rows_by_split["calibration"], dtype=np.int64)
        val_rows = np.asarray(rows_by_split["validation"], dtype=np.int64)
        test_rows = np.asarray(rows_by_split["test"], dtype=np.int64)
        all_eval_rows = np.concatenate([cal_rows, val_rows, test_rows])

        raw_vals, raw_basis_full = covariance_eigh(x, cal_rows)
        input_eigs[LAYERS.index(layer)] = raw_vals
        raw_basis = raw_basis_full[:, :MAX_RANK].copy()
        stats = spectrum_stats(raw_vals)
        spectra_rows.append({"layer": layer, "spectrum": "shared_calibration_input", "domain": "all", "sample_count": len(cal_rows), **stats, "evidence_type": "MEASURED"})

        # Domain spectra are calibration-only diagnostics.
        for di, dom in enumerate(DOMAINS):
            dr = np.asarray([r for r in cal_rows if row_domain[int(r)] == dom], dtype=np.int64)
            if len(dr) >= 32:
                dv, _ = covariance_eigh(x, dr)
                domain_eigs[LAYERS.index(layer), di] = dv
                spectra_rows.append({"layer": layer, "spectrum": "domain_calibration_input", "domain": dom, "sample_count": len(dr), **spectrum_stats(dv), "evidence_type": "MEASURED"})

        weights = {}
        for expert in selected:
            gate, up, down, gu_sha, dn_sha = p8.load_bf16_expert(ck, layer, expert)
            weights[expert] = (gate, up, down)
            weight_hashes[f"{layer}/{expert}"] = {"gate_up_sha256": gu_sha, "down_sha256": dn_sha}

        # Per-expert conditional input spectra and alignment with the shared basis.
        for ei, expert in enumerate(selected):
            rr, _ss = p8.slots_for_expert(ids, rows_by_split["calibration"], expert)
            if len(rr) >= 8:
                ev, _eb = covariance_eigh(x, rr)
                expert_eigs[LAYERS.index(layer), ei] = ev
                row = {"layer": layer, "spectrum": "expert_conditional_input", "expert": expert, "frequency_class": classes[expert], "domain": "all", "sample_count": len(rr), **spectrum_stats(ev), "evidence_type": "MEASURED"}
                for r in [128, 352, 578, 833, 1024, 1488]:
                    B = raw_basis[:, :r]
                    captured = float(np.sum((B.T @ (x[torch.tensor(rr, dtype=torch.long)].numpy().astype(np.float64).T @ x[torch.tensor(rr, dtype=torch.long)].numpy().astype(np.float64) / len(rr)) @ B).diagonal()))
                    row[f"shared_alignment_r{r}"] = captured / max(float(np.sum(ev)), 1e-300)
                spectra_rows.append(row)

        # Bases. Router-weighted covariance is algebraically identical to raw row covariance when top8 probabilities sum to one;
        # retain it as an explicit control row rather than fitting duplicate noise.
        prob_sum = probs.sum(dim=1)
        router_weighted_note = {
            "prob_sum_min": float(prob_sum.min()),
            "prob_sum_max": float(prob_sum.max()),
            "prob_sum_mean": float(prob_sum.mean()),
            "note": "sum of selected top8 probabilities is one for capture rows, so full router-weighted covariance equals raw token covariance",
        }
        functional_basis = functional_diag_basis(x, cal_rows, [(weights[e][0], weights[e][1]) for e in selected])
        random_basis = random_orthogonal(2048, MAX_RANK, 20261210 + layer)
        bases = {
            "raw_input_pca": raw_basis,
            "router_weighted_pca": raw_basis,
            "functional_diag_weighted": functional_basis,
            "random_orthogonal_control": random_basis,
        }

        # Shared down-intermediate diagnostic basis from exact calibration hidden states of selected experts.
        hs_cal = []
        for expert in selected:
            rr, _ss = p8.slots_for_expert(ids, rows_by_split["calibration"], expert)
            if len(rr):
                gate, up, down = weights[expert]
                xe = x[torch.tensor(rr, dtype=torch.long)]
                hx = torch.nn.functional.silu(xe @ torch.tensor(gate).T) * (xe @ torch.tensor(up).T)
                hs_cal.append(hx)
        Hcal = torch.cat(hs_cal, dim=0) if hs_cal else torch.empty(0, 512)
        if len(Hcal):
            Hn = Hcal.numpy().astype(np.float64)
            Ch = Hn.T @ Hn / len(Hn)
            _sh, Uh = np.linalg.eigh(Ch)
            down_basis = Uh[:, ::-1].copy()
        else:
            down_basis = np.zeros((512, 0))

        # Input reconstruction transfer for every basis.
        for bname, basis in bases.items():
            for split, rows in [("calibration", cal_rows), ("validation", val_rows), ("test", test_rows)]:
                Xs = x[torch.tensor(rows, dtype=torch.long)]
                xn = Xs.norm(dim=1).clamp_min(1e-20)
                B = torch.tensor(basis, dtype=torch.float32)
                zfull = Xs @ B
                for r in RANKS:
                    rr = min(r, B.shape[1])
                    rec = (zfull[:, :rr] @ B[:, :rr].T - Xs).norm(dim=1) / xn
                    spectra_rows.append({
                        "layer": layer,
                        "spectrum": "input_reconstruction_transfer",
                        "basis_type": bname,
                        "rank": r,
                        "split": split,
                        "sample_count": len(rows),
                        "mean_relative_l2": float(rec.mean()),
                        "p90_relative_l2": float(rec.quantile(0.9)),
                        "max_relative_l2": float(rec.max()),
                        "evidence_type": "MEASURED",
                    })

        # Nonlinear expert projection oracle.
        for expert in selected:
            gate, up, down = weights[expert]
            slot_data = {}
            for split, rows in [("calibration", rows_by_split["calibration"]), ("validation", rows_by_split["validation"]), ("test", rows_by_split["test"])]:
                rr, ss = p8.slots_for_expert(ids, rows, expert)
                if args.max_expert_slots and len(rr) > args.max_expert_slots:
                    keep = np.linspace(0, len(rr) - 1, args.max_expert_slots).round().astype(np.int64)
                    rr, ss = rr[keep], ss[keep]
                slot_data[split] = (rr, ss)
            all_rr = np.concatenate([slot_data[s][0] for s in ["calibration", "validation", "test"]])
            if len(all_rr) == 0:
                continue
            all_pw = torch.tensor(
                [float(probs[int(row), int(col)]) for split in ["calibration", "validation", "test"] for row, col in zip(slot_data[split][0], slot_data[split][1])],
                dtype=torch.float32,
            )
            xe_all = x[torch.tensor(all_rr, dtype=torch.long)]
            bounds = {}
            pos = 0
            for split in ["calibration", "validation", "test"]:
                nsp = len(slot_data[split][0])
                bounds[split] = slice(pos, pos + nsp)
                pos += nsp

            eval_cache = {}
            for bname, basis in bases.items():
                if bname == "router_weighted_pca" and "raw_input_pca" in eval_cache:
                    evaluated = eval_cache["raw_input_pca"]
                else:
                    evaluated = eval_expert_projection(xe_all, gate, up, down, basis, RANKS, down_basis)
                    eval_cache[bname] = evaluated
                exact = evaluated["exact"]
                for variant, by_rank in evaluated["variants"].items():
                    for r, met in by_rank.items():
                        for split in ["calibration", "validation", "test"]:
                            sl = bounds[split]
                            nsp = sl.stop - sl.start
                            if nsp == 0:
                                continue
                            row = {
                                "layer": layer,
                                "expert": expert,
                                "frequency_class": classes[expert],
                                "basis_type": bname,
                                "rank": r,
                                "variant": variant,
                                "split": split,
                                "sample_count": nsp,
                            }
                            for prefix, key in [("gate", "g_rel"), ("up", "u_rel"), ("intermediate", "h_rel"), ("output", "y_rel"), ("input_projection", "x_rel")]:
                                vals = met[key][sl]
                                m, p50, p90, p99 = quantiles(vals)
                                row[f"{prefix}_mean"] = m
                                row[f"{prefix}_p50"] = p50
                                row[f"{prefix}_p90"] = p90
                                row[f"{prefix}_p99"] = p99
                            vals = met["sign_flip"][sl]
                            row["gate_sign_flip_mean"] = float(np.mean(vals))
                            row["gate_sign_flip_p90"] = float(np.quantile(vals, 0.9))
                            for dom in DOMAINS:
                                idx = [i for i in range(sl.start, sl.stop) if row_domain[int(all_rr[i])] == dom]
                                row[f"domain_{dom}_mean"] = float(np.mean(met["y_rel"][idx])) if idx else float("nan")
                                row[f"domain_{dom}_count"] = len(idx)
                            row["evidence_type"] = EVIDENCE
                            oracle_rows.append(row)

                # Compact residual capture and correction diagnostics only for raw shared basis and deployment-relevant ranks.
                if bname == "raw_input_pca" and "joint_gate_up" in evaluated["variants"]:
                    for r in KEY_RESIDUAL_RANKS:
                        if r not in evaluated["variants"]["joint_gate_up"]:
                            continue
                        met = evaluated["variants"]["joint_gate_up"][r]
                        yres = (exact["y"] - met["y"]).numpy().astype(np.float32)
                        yref = exact["y"].numpy().astype(np.float32)
                        # Capped position-aligned residuals for downstream audit.
                        for split in ["validation", "test"]:
                            sl = bounds[split]
                            idxs = list(range(sl.start, min(sl.stop, sl.start + 128)))
                            for i in idxs[:64]:
                                compact_residuals.append({
                                    "layer": layer,
                                    "expert": expert,
                                    "rank": r,
                                    "split": split,
                                    "token_row": int(all_rr[i]),
                                    "domain": row_domain[int(all_rr[i])],
                                    "routing_weight": float(probs[int(all_rr[i]), slot_data[split][1][i - sl.start]]),
                                    "residual": yres[i].astype(np.float16),
                                })

                        # Residual covariance/effective rank, shared across selected experts is accumulated later; per-expert here.
                        for split in ["calibration", "validation", "test"]:
                            sl = bounds[split]
                            if sl.stop == sl.start:
                                continue
                            res = yres[sl].astype(np.float64)
                            ref = yref[sl].astype(np.float64)
                            if len(res) >= 8:
                                Cres = res.T @ res / len(res)
                                ev = np.linalg.eigvalsh(Cres)[::-1]
                                rst = spectrum_stats(ev)
                            else:
                                rst = {"effective_rank": float("nan"), "rank90": 0, "rank95": 0, "rank99": 0, "total_energy": float("nan")}
                            rel = np.linalg.norm(res, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-20)
                            mixture_rows.append({
                                "layer": layer,
                                "expert": expert,
                                "rank": r,
                                "split": split,
                                "sample_count": len(res),
                                "individual_relative_error_mean": float(np.mean(rel)),
                                "individual_relative_error_p90": float(np.quantile(rel, 0.9)),
                                "residual_mean_norm": float(np.mean(np.linalg.norm(res, axis=1))),
                                **{f"residual_{k}": v for k, v in rst.items()},
                                "cancellation_measurement": "not_full_top8_partial_selected_experts_only",
                                "evidence_type": "MEASURED_PARTIAL_MIXTURE_BLOCKED_FULL_TOP8",
                            })

                        # Shared mean correction and small linear correction fitted on calibration residuals only.
                        for split in ["validation", "test"]:
                            slv = bounds[split]
                            slc = bounds["calibration"]
                            if slv.stop == slv.start or slc.stop == slc.start:
                                continue
                            res_cal = torch.tensor(yres[slc], dtype=torch.float32)
                            res_val = torch.tensor(yres[slv], dtype=torch.float32)
                            ref_val = torch.tensor(yref[slv], dtype=torch.float32)
                            base_rel = (res_val.norm(dim=1) / ref_val.norm(dim=1).clamp_min(1e-20)).numpy()
                            corrections = {"none": torch.zeros_like(res_val)}
                            corrections["shared_mean_bias"] = res_cal.mean(dim=0, keepdim=True).expand_as(res_val)
                            # PCA-input low-rank ridgeless least squares. Runtime input x is deployable; teacher residuals only train coefficients.
                            for cr in [4, 8, 16]:
                                Bc = torch.tensor(basis[:, :cr].copy(), dtype=torch.float32)
                                zc = xe_all[slc] @ Bc
                                zv = xe_all[slv] @ Bc
                                # ridge least squares in the low-dimensional z space
                                lam = 1e-3 * torch.eye(cr)
                                coef = torch.linalg.solve(zc.T @ zc + lam, zc.T @ res_cal)
                                corrections[f"shared_linear_lowrank{cr}_from_runtime_x"] = zv @ coef
                                # Router-weighted least squares prioritizes slots by their routed contribution.
                                # It is a bounded router-conditioned training variant, not teacher-oracle input.
                                pc = all_pw[slc].clamp_min(1e-8).sqrt().unsqueeze(1)
                                zcw = zc * pc
                                rcw = res_cal * pc
                                coef_rw = torch.linalg.solve(zcw.T @ zcw + lam, zcw.T @ rcw)
                                corrections[f"shared_linear_lowrank{cr}_router_weighted_fit"] = zv @ coef_rw
                            for cname, corr in corrections.items():
                                rem = res_val - corr
                                relc = (rem.norm(dim=1) / ref_val.norm(dim=1).clamp_min(1e-20)).numpy()
                                if cname == "none":
                                    extra_bytes = 0
                                elif cname == "shared_mean_bias":
                                    extra_bytes = 2048 * 2
                                elif "lowrank4" in cname:
                                    extra_bytes = 4 * 2048 * 2
                                elif "lowrank8" in cname:
                                    extra_bytes = 8 * 2048 * 2
                                elif "lowrank16" in cname:
                                    extra_bytes = 16 * 2048 * 2
                                else:
                                    extra_bytes = 4 * 2048 * 2
                                compensation_rows.append({
                                    "layer": layer,
                                    "expert": expert,
                                    "rank": r,
                                    "split": split,
                                    "correction": cname,
                                    "sample_count": len(res_val),
                                    "baseline_relative_error_mean": float(np.mean(base_rel)),
                                    "corrected_relative_error_mean": float(np.mean(relc)),
                                    "corrected_relative_error_p90": float(np.quantile(relc, 0.9)),
                                    "residual_reduction_fraction": float(1.0 - np.mean(relc) / max(np.mean(base_rel), 1e-300)),
                                    "extra_bytes_per_expert_measured": extra_bytes,
                                    "extra_bytes_shared_per_layer_measured": 0,
                                    "extra_bytes_projected_40_layers": extra_bytes * 256 * 40,
                                    "deployable_inputs": "runtime_hidden_x_and_fixed_trained_coefficients" if cname != "none" else "none",
                                    "full_top8_status": "BLOCKED_PARTIAL_SELECTED_EXPERTS_ONLY",
                                    "evidence_type": "MEASURED_BOUNDED_CORRECTION_DIAGNOSTIC",
                                })

        # Router covariance control record.
        spectra_rows.append({"layer": layer, "spectrum": "router_weighted_covariance_identity_control", "sample_count": len(cal_rows), **router_weighted_note, "evidence_type": "ANALYTICAL"})

        # Optimized low-bit controls on the high-frequency expert only. Actual encode/decode, no fake-quant claim.
        high_expert = selected[0]
        gate, up, down = weights[high_expert]
        rr_cal, _ = p8.slots_for_expert(ids, rows_by_split["calibration"], high_expert)
        rr_val, _ = p8.slots_for_expert(ids, rows_by_split["validation"], high_expert)
        rr_test, _ = p8.slots_for_expert(ids, rows_by_split["test"], high_expert)
        if len(rr_cal) and len(rr_val) and len(rr_test):
            xcal = x[torch.tensor(rr_cal, dtype=torch.long)]
            hcal = torch.nn.functional.silu(xcal @ torch.tensor(gate).T) * (xcal @ torch.tensor(up).T)
            aw_x = torch.mean(xcal * xcal, dim=0).numpy() + 1e-12
            aw_h = torch.mean(hcal * hcal, dim=0).numpy() + 1e-12
            controls = make_lowbit_controls(gate, up, down, aw_x, aw_h)
            for method, qweights, byte_info in controls:
                qg, qu, qd = qweights
                for split, rr in [("validation", rr_val), ("test", rr_test)]:
                    xe = x[torch.tensor(rr, dtype=torch.long)]
                    y0 = (torch.nn.functional.silu(xe @ torch.tensor(gate).T) * (xe @ torch.tensor(up).T)) @ torch.tensor(down).T
                    yq = (torch.nn.functional.silu(xe @ torch.tensor(qg).T) * (xe @ torch.tensor(qu).T)) @ torch.tensor(qd).T
                    rel = rel_rows(yq, y0)
                    lowbit_rows.append({
                        "layer": layer,
                        "expert": high_expert,
                        "frequency_class": classes[high_expert],
                        "method": method,
                        "split": split,
                        "sample_count": len(rr),
                        "physical_bytes_per_expert": byte_info["bytes"],
                        "bpw_effective": byte_info["bytes"] * 8 / EXPERT_PARAMS,
                        "payload_bytes": byte_info["payload_bytes"],
                        "scale_metadata_bytes": byte_info["scale_metadata_bytes"],
                        "validation_mean": float(np.mean(rel)) if split == "validation" else "",
                        "validation_p90": float(np.quantile(rel, 0.9)) if split == "validation" else "",
                        "test_mean": float(np.mean(rel)) if split == "test" else "",
                        "test_p90": float(np.quantile(rel, 0.9)) if split == "test" else "",
                        "relative_l2_mean": float(np.mean(rel)),
                        "relative_l2_p50": float(np.quantile(rel, 0.5)),
                        "relative_l2_p90": float(np.quantile(rel, 0.9)),
                        "relative_l2_p99": float(np.quantile(rel, 0.99)),
                        "projection_bytes_40x256": byte_info["bytes"] * 40 * 256,
                        "projection_gb_40x256": byte_info["bytes"] * 40 * 256 / 1e9,
                        "budget_compliant_projection": byte_info["bytes"] * 40 * 256 <= BUDGET_BYTES,
                        "evidence_type": "MEASURED_ACTUAL_ENCODE_DECODE_SURROGATE_CAPTURE",
                    })

        print(f"layer {layer}: done", flush=True)

    # Bounded full-top8 mixture probe on layer 10.  This downloads only the union of
    # routed BF16 expert slices needed for 24 token rows; it is not a full checkpoint.
    # The probe measures aggregate cancellation/correction structure that per-expert
    # rows cannot measure.  Coverage is intentionally tiny and therefore BLOCKED for
    # representative claims, but it is exact within these positions.
    try:
        mixture_layer = 10
        rows_per_split_probe = 8
        print(f"layer {mixture_layer}: bounded full-top8 mixture probe", flush=True)
        xm, idsm = load_layer_activation(dump, mixture_layer)
        router_bytes = ck.cached_first_dim(f"model.language_model.layers.{mixture_layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{mixture_layer}")
        router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
        probsm = routing_probs(xm, idsm, router)
        cal_probe = np.asarray(rows_by_split["calibration"][:rows_per_split_probe], dtype=np.int64)
        val_probe = np.asarray(rows_by_split["validation"][:rows_per_split_probe], dtype=np.int64)
        test_probe = np.asarray(rows_by_split["test"][:rows_per_split_probe], dtype=np.int64)
        probe_rows = np.concatenate([cal_probe, val_probe, test_probe])
        unique_experts = sorted({int(e) for row in probe_rows for e in idsm[row].tolist()})
        probe_weights = {}
        probe_hashes = {}
        for expert in unique_experts:
            gate, up, down, gu_sha, dn_sha = p8.load_bf16_expert(ck, mixture_layer, expert)
            probe_weights[expert] = (
                torch.tensor(gate, dtype=torch.float32),
                torch.tensor(up, dtype=torch.float32),
                torch.tensor(down, dtype=torch.float32),
            )
            probe_hashes[str(expert)] = {"gate_up_sha256": gu_sha, "down_sha256": dn_sha}
        raw_vals_m, raw_basis_m = covariance_eigh(xm, np.asarray(rows_by_split["calibration"], dtype=np.int64))
        Bm = torch.tensor(raw_basis_m[:, :MAX_RANK].copy(), dtype=torch.float32)
        probe_outputs = {}
        for split, rows in [("calibration", cal_probe), ("validation", val_probe), ("test", test_probe)]:
            entries = []
            for row in rows:
                xrow = xm[int(row)].unsqueeze(0)
                zmax = xrow @ Bm
                exact_mix = torch.zeros(1, 2048)
                proj_mix = {r: torch.zeros(1, 2048) for r in KEY_RESIDUAL_RANKS}
                individual_weighted = {r: 0.0 for r in KEY_RESIDUAL_RANKS}
                individual_reference = 0.0
                for col in range(idsm.shape[1]):
                    expert = int(idsm[int(row), col])
                    pw = float(probsm[int(row), col])
                    gt, ut, dt = probe_weights[expert]
                    g0 = xrow @ gt.T
                    u0 = xrow @ ut.T
                    h0 = torch.nn.functional.silu(g0) * u0
                    y0 = h0 @ dt.T
                    exact_mix += pw * y0
                    individual_reference += pw * float(y0.norm())
                    ag = gt @ Bm
                    au = ut @ Bm
                    for r in KEY_RESIDUAL_RANKS:
                        zr = zmax[:, :r]
                        gp = zr @ ag[:, :r].T
                        upr = zr @ au[:, :r].T
                        yp = (torch.nn.functional.silu(gp) * upr) @ dt.T
                        proj_mix[r] += pw * yp
                        individual_weighted[r] += pw * float((yp - y0).norm())
                entries.append({"row": int(row), "exact": exact_mix, "proj": proj_mix, "individual_weighted": individual_weighted, "individual_reference": individual_reference})
            probe_outputs[split] = entries

        mean_bias = {}
        for r in KEY_RESIDUAL_RANKS:
            residuals_cal = torch.cat([e["exact"] - e["proj"][r] for e in probe_outputs["calibration"]], dim=0)
            mean_bias[r] = residuals_cal.mean(dim=0, keepdim=True)
        for r in KEY_RESIDUAL_RANKS:
            for split in ["calibration", "validation", "test"]:
                mix_rel, ind_rel, rem_mean, rem_p90 = [], [], [], []
                domains = []
                cancel_rows = []
                for e in probe_outputs[split]:
                    residual = e["exact"] - e["proj"][r]
                    rel = float(residual.norm() / e["exact"].norm().clamp_min(1e-20))
                    mix_rel.append(rel)
                    ind_rel.append(e["individual_weighted"][r] / max(e["individual_reference"], 1e-20))
                    cancel_rows.append(float(residual.norm()) / max(e["individual_weighted"][r], 1e-20))
                    corrected = residual - mean_bias[r]
                    rem = float(corrected.norm() / e["exact"].norm().clamp_min(1e-20))
                    rem_mean.append(rem)
                    domains.append(row_domain[e["row"]])
                    if r == 1488 and split in {"validation", "test"}:
                        compact_residuals.append({
                            "layer": mixture_layer,
                            "expert": -1,
                            "rank": r,
                            "split": split,
                            "token_row": e["row"],
                            "domain": row_domain[e["row"]],
                            "routing_weight": 1.0,
                            "residual": residual.squeeze(0).numpy().astype(np.float16),
                        })
                mixture_rows.append({
                    "layer": mixture_layer,
                    "expert": "full_top8_mixture",
                    "rank": r,
                    "split": split,
                    "sample_count": len(probe_outputs[split]),
                    "mixture_relative_error_mean": float(np.mean(mix_rel)),
                    "mixture_relative_error_p90": float(np.quantile(mix_rel, 0.9)),
                    "individual_weighted_relative_error_mean": float(np.mean(ind_rel)),
                    "cancellation_ratio_mixture_over_individual": float(np.mean(mix_rel) / max(np.mean(ind_rel), 1e-300)),
                    "per_row_residual_cancellation_mean": float(np.mean(cancel_rows)),
                    "per_row_residual_cancellation_note": "||sum p r_e|| / sum p||r_e|| per row; pure cancellation measure without reference normalization",
                    "mean_bias_corrected_mixture_error_mean": float(np.mean(rem_mean)),
                    "mean_bias_corrected_mixture_error_p90": float(np.quantile(rem_mean, 0.9)),
                    "unique_experts_in_probe": len(unique_experts),
                    "domains": ";".join(domains),
                    "cancellation_measurement": "exact_full_top8_bounded_positions",
                    "evidence_type": "MEASURED_FULL_TOP8_TINY_PROBE_SURROGATE_CAPTURE",
                })
                compensation_rows.append({
                    "layer": mixture_layer,
                    "expert": "full_top8_mixture",
                    "rank": r,
                    "split": split,
                    "correction": "shared_mixture_mean_bias_probe",
                    "sample_count": len(probe_outputs[split]),
                    "baseline_relative_error_mean": float(np.mean(mix_rel)),
                    "corrected_relative_error_mean": float(np.mean(rem_mean)),
                    "corrected_relative_error_p90": float(np.quantile(rem_mean, 0.9)),
                    "residual_reduction_fraction": float(1.0 - np.mean(rem_mean) / max(np.mean(mix_rel), 1e-300)),
                    "extra_bytes_per_expert_measured": 0,
                    "extra_bytes_shared_per_layer_measured": 2048 * 2,
                    "extra_bytes_projected_40_layers": 2048 * 2 * 40,
                    "deployable_inputs": "fixed_trained_bias_only",
                    "full_top8_status": "MEASURED_TINY_PROBE_NOT_REPRESENTATIVE",
                    "evidence_type": "MEASURED_BOUNDED_CORRECTION_DIAGNOSTIC",
                })
        weight_hashes[f"{mixture_layer}/full_top8_probe"] = probe_hashes
    except Exception as exc:
        mixture_rows.append({
            "layer": 10,
            "expert": "full_top8_mixture",
            "rank": 0,
            "split": "all",
            "sample_count": 0,
            "cancellation_measurement": "BLOCKED_EXCEPTION",
            "error": repr(exc),
            "evidence_type": "BLOCKED",
        })

    print("writing artifacts", flush=True)
    oracle_fields = [
        "layer", "expert", "frequency_class", "basis_type", "rank", "variant", "split", "sample_count",
        "gate_mean", "gate_p50", "gate_p90", "gate_p99", "up_mean", "up_p50", "up_p90", "up_p99",
        "intermediate_mean", "intermediate_p50", "intermediate_p90", "intermediate_p99",
        "output_mean", "output_p50", "output_p90", "output_p99", "input_projection_mean", "input_projection_p50", "input_projection_p90", "input_projection_p99",
        "gate_sign_flip_mean", "gate_sign_flip_p90",
    ] + [f"domain_{d}_mean" for d in DOMAINS] + [f"domain_{d}_count" for d in DOMAINS] + ["evidence_type"]
    write_csv(outdir / "SHARED_BASIS_ORACLE.csv", oracle_rows, oracle_fields)

    spectra_fields = sorted({k for row in spectra_rows for k in row})
    write_csv(outdir / "INPUT_SPECTRA.csv", spectra_rows, spectra_fields)
    write_csv(outdir / "MIXTURE_RESIDUAL_STRUCTURE.csv", mixture_rows, sorted({k for row in mixture_rows for k in row}) if mixture_rows else ["layer"])
    write_csv(outdir / "COMPENSATION_PARETO.csv", compensation_rows, sorted({k for row in compensation_rows for k in row}) if compensation_rows else ["layer"])
    write_csv(outdir / "OPTIMIZED_LOWBIT_CONTROLS.csv", lowbit_rows, sorted({k for row in lowbit_rows for k in row}) if lowbit_rows else ["layer"])

    np.savez_compressed(
        outdir / "INPUT_SPECTRA.npz",
        input_eigenvalues=input_eigs,
        expert_conditional_eigenvalues=expert_eigs,
        domain_eigenvalues=domain_eigs,
        layer_ids=np.asarray(LAYERS, dtype=np.int32),
        expert_ids=np.asarray(meta_experts, dtype=np.int32),
        frequency_classes=np.asarray(meta_classes),
        domains=np.asarray(DOMAINS),
        ranks=np.asarray(RANKS, dtype=np.int32),
    )

    if compact_residuals:
        # The bounded exact full-top8 probe rows (expert -1) are the scarcest and
        # most valuable evidence; never let per-expert rows crowd them out of the cap.
        compact_residuals.sort(key=lambda r: 0 if r["expert"] == -1 else 1)
        max_len = min(len(compact_residuals), 4096)
        compact_residuals = compact_residuals[:max_len]
        np.savez_compressed(
            outdir / "POSITION_ALIGNED_RESIDUALS.npz",
            residual=np.stack([r["residual"] for r in compact_residuals]),
            layer=np.asarray([r["layer"] for r in compact_residuals], dtype=np.int32),
            expert=np.asarray([r["expert"] for r in compact_residuals], dtype=np.int32),
            rank=np.asarray([r["rank"] for r in compact_residuals], dtype=np.int32),
            token_row=np.asarray([r["token_row"] for r in compact_residuals], dtype=np.int64),
            routing_weight=np.asarray([r["routing_weight"] for r in compact_residuals], dtype=np.float32),
            split=np.asarray([r["split"] for r in compact_residuals]),
            domain=np.asarray([r["domain"] for r in compact_residuals]),
        )
    else:
        np.savez_compressed(outdir / "POSITION_ALIGNED_RESIDUALS.npz", residual=np.zeros((0, 2048), dtype=np.float16))

    execution_examples = {}
    for r, bgu, bd in [(352, 2, 2), (578, 1, 2), (833, 2, 1), (1488, 1, 1)]:
        # Top8 amortizes the shared projection over eight active experts.  MACs are
        # multiply-accumulate operations per token per active expert; bytes read are
        # compressed payload bytes actually touched per token per active expert.
        shared_mac = 2048 * r / 8
        gu_mac = 2 * 512 * r
        down_mac = 2048 * 512
        shared_bytes = 2048 * r * 2 / 8
        gu_bytes = 2 * 512 * r * bgu / 8
        down_bytes = 2048 * 512 * bd / 8
        execution_examples[f"r{r}_gu{bgu}bit_down{bd}bit"] = {
            "macs_per_token_per_active_expert": int(shared_mac + gu_mac + down_mac),
            "original_bf16_macs_per_token_per_active_expert": int(2 * 512 * 2048 + 2048 * 512),
            "amortized_compressed_bytes_read_per_token_per_active_expert": int(shared_bytes + gu_bytes + down_bytes),
            "original_bf16_bytes_read_per_active_expert": int(3 * 2048 * 512 * 2),
            "dense_materialization_required": False,
            "measurement_status": "ANALYTICAL_EXECUTION_ACCOUNTING_NOT_KERNEL_MEASURED",
        }
    physical = {
        "budget_bytes": BUDGET_BYTES,
        "expert_params_per_expert": EXPERT_PARAMS,
        "total_original_expert_params": TOTAL_EXPERT_PARAMS,
        "shared_basis_formula": "40*2048*r*2 + 40*256*2*512*r*b_gu/8 + 40*256*2048*512*b_down/8",
        "conservative_row_scale_bytes": conservative_scale_bytes(),
        "execution_examples": execution_examples,
        "lowbit_execution_note": "optimized low-bit controls are actual encode/decode quality measurements, but no fused CPU kernel, decode latency or peak-RSS deployment measurement is claimed",
        "metadata_not_included": ["codebooks", "block bitmaps", "entropy indexes", "alignment padding", "routing changes", "non-expert tensors"],
        "note": "oracle basis rows are not deployable models; low-bit controls have actual encode/decode bytes per expert but bounded coverage",
    }
    (outdir / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n")

    audit = {
        "git_head": git_head(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "activation_dump": str(dump),
        "capture_manifest": manifest,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "domain_labels_path": str(labels_path),
        "domain_labels_sha256": labels_sha,
        "tokenizer_path": str(tokenizer_path),
        "hf_token_count_full_corpus": hf_tokens,
        "split_counts": split_counts,
        "split_metadata": split_meta,
        "domain_details": domain_details,
        "selection_details": selection_details,
        "weight_hashes": weight_hashes,
        "max_expert_slots_per_split": args.max_expert_slots,
        "calibration_use": "input covariance/shared bases, functional weighting heuristic, down diagnostic basis, low-bit scales/thresholds/clipping, correction coefficients",
        "validation_test_use": "evaluation only",
        "activation_source_limitation": "local llama.cpp GGUF research capture; surrogate for full BF16 end-to-end inference",
        "full_top8_limitation": "full routed mixture reconstruction requires all top8 expert weights per token and is marked BLOCKED where not measured; residual structure is partial selected-expert diagnostic",
        "environment": {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__},
        "runtime_seconds": time.time() - start_time,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    (outdir / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print("done", flush=True)


# ---- low-bit controls ----

def _scale_weighted(absvals: np.ndarray, weights: np.ndarray) -> float:
    den = float(np.sum(weights))
    return float(np.sum(weights * absvals) / max(den, 1e-300))


def quantize_sign(w: np.ndarray, act: np.ndarray, group: int | None = None) -> tuple[np.ndarray, dict]:
    out = np.empty_like(w, dtype=np.float32)
    if group is None:
        scales = []
        for i, row in enumerate(w):
            s = _scale_weighted(np.abs(row), act)
            out[i] = s * np.sign(row)
            scales.append(s)
        scale_count = len(scales)
    else:
        scale_count = 0
        for i, row in enumerate(w):
            for j in range(0, w.shape[1], group):
                jj = min(j + group, w.shape[1])
                s = _scale_weighted(np.abs(row[j:jj]), act[j:jj])
                out[i, j:jj] = s * np.sign(row[j:jj])
                scale_count += 1
    return out, {"scale_count": scale_count, "scale_bytes": scale_count * 4}


def quantize_ternary(w: np.ndarray, act: np.ndarray, group: int | None = None) -> tuple[np.ndarray, dict]:
    out = np.zeros_like(w, dtype=np.float32)
    scale_count = 0

    def fit(seg: np.ndarray, aw: np.ndarray) -> np.ndarray:
        nonlocal scale_count
        a = np.abs(seg)
        best_q = np.zeros_like(seg)
        best_err = float("inf")
        # calibration-only threshold/scale grid; weighted by activation column importance
        for qfrac in [0.25, 0.4, 0.55, 0.7, 0.85]:
            thr = np.quantile(a, qfrac)
            mask = a >= thr
            if not np.any(mask):
                continue
            s = float(np.sum(aw[mask] * a[mask]) / max(np.sum(aw[mask]), 1e-300))
            q = s * np.sign(seg) * mask
            err = float(np.sum(aw * (q - seg) ** 2))
            if err < best_err:
                best_err = err
                best_q = q
        scale_count += 1
        return best_q

    if group is None:
        for i, row in enumerate(w):
            out[i] = fit(row, act)
    else:
        for i, row in enumerate(w):
            for j in range(0, w.shape[1], group):
                jj = min(j + group, w.shape[1])
                out[i, j:jj] = fit(row[j:jj], act[j:jj])
    return out, {"scale_count": scale_count, "scale_bytes": scale_count * 4}


def quantize_affine4(w: np.ndarray, act: np.ndarray, optimized_clip: bool) -> tuple[np.ndarray, dict]:
    out = np.empty_like(w, dtype=np.float32)
    scale_count = 0
    for i, row in enumerate(w):
        candidates = []
        if optimized_clip:
            clips = [float(np.quantile(np.abs(row), q)) for q in [1.0, 0.995, 0.99, 0.98]]
        else:
            clips = [float(np.max(np.abs(row)))]
        for clip in clips:
            lo, hi = -clip, clip
            if hi <= lo:
                q = np.zeros_like(row)
                err = float(np.sum(act * (q - row) ** 2))
                candidates.append((err, q))
                continue
            scale = (hi - lo) / 3.0
            # A real affine integer codebook has an integer zero-point.  Evaluate
            # the two nearest representable zero-points rather than using a
            # non-integer real offset that cannot be stored in a 2-bit code.
            zp0 = -lo / scale
            for zp in {int(np.floor(zp0)), int(np.ceil(zp0))}:
                zp = min(3, max(0, zp))
                qf = np.clip(np.round(row / scale + zp), 0, 3)
                q = ((qf - zp) * scale).astype(np.float32)
                err = float(np.sum(act * (q - row) ** 2))
                candidates.append((err, q))
        out[i] = min(candidates, key=lambda z: z[0])[1]
        scale_count += 2  # FP32 scale and zero-point
    return out, {"scale_count": scale_count, "scale_bytes": scale_count * 4}



def fit_lloyd_codebook(values: np.ndarray, levels: int = 4, iterations: int = 20, seed: int = 20261210) -> np.ndarray:
    flat = values.reshape(-1).astype(np.float64)
    if len(flat) > 200_000:
        rng = np.random.default_rng(seed)
        flat = flat[rng.choice(len(flat), 200_000, replace=False)]
    qs = np.linspace(0.05, 0.95, levels)
    centers = np.quantile(flat, qs)
    for _ in range(iterations):
        idx = np.argmin((flat[:, None] - centers[None, :]) ** 2, axis=1)
        new = centers.copy()
        for k in range(levels):
            if np.any(idx == k):
                new[k] = float(np.mean(flat[idx == k]))
        if np.max(np.abs(new - centers)) < 1e-10:
            break
        centers = new
    return centers.astype(np.float32)


def quantize_with_codebook(w: np.ndarray, centers: np.ndarray) -> np.ndarray:
    flat = w.reshape(-1)
    idx = np.argmin((flat[:, None] - centers[None, :]) ** 2, axis=1)
    return centers[idx].reshape(w.shape).astype(np.float32)

def matrix_payload_bytes(shape: tuple[int, int], bits: float) -> int:
    return int(math.ceil(shape[0] * shape[1] * bits / 8))


def combine_control_bytes(gate, up, down, infos, bits: float) -> dict:
    payload = sum(matrix_payload_bytes(m.shape, bits) for m in [gate, up, down])
    scales = sum(info["scale_bytes"] for info in infos)
    return {"payload_bytes": payload, "scale_metadata_bytes": scales, "bytes": payload + scales}


def make_lowbit_controls(gate: np.ndarray, up: np.ndarray, down: np.ndarray, aw_x: np.ndarray, aw_h: np.ndarray):
    controls = []
    for group, suffix in [(None, "row"), (64, "g64")]:
        qg, ig = quantize_sign(gate, aw_x, group)
        qu, iu = quantize_sign(up, aw_x, group)
        qd, idn = quantize_sign(down, aw_h, group)
        controls.append((f"sign_weighted_optscale_{suffix}", (qg, qu, qd), combine_control_bytes(gate, up, down, [ig, iu, idn], 1.0)))
    for group, suffix in [(None, "row"), (64, "g64")]:
        qg, ig = quantize_ternary(gate, aw_x, group)
        qu, iu = quantize_ternary(up, aw_x, group)
        qd, idn = quantize_ternary(down, aw_h, group)
        controls.append((f"ternary_weighted_opthr_{suffix}_2bitpacked", (qg, qu, qd), combine_control_bytes(gate, up, down, [ig, iu, idn], 2.0)))
    for opt, suffix in [(False, "minmax"), (True, "calibration_clip_weighted")]:
        qg, ig = quantize_affine4(gate, aw_x, opt)
        qu, iu = quantize_affine4(up, aw_x, opt)
        qd, idn = quantize_affine4(down, aw_h, opt)
        controls.append((f"affine4_{suffix}_row_2bitpacked", (qg, qu, qd), combine_control_bytes(gate, up, down, [ig, iu, idn], 2.0)))

    # Shared Lloyd codebooks: one for gate/up because they share input activation statistics,
    # one for down because its input is the nonlinear intermediate activation.
    cb_gu = fit_lloyd_codebook(np.concatenate([gate.reshape(-1), up.reshape(-1)]))
    cb_down = fit_lloyd_codebook(down.reshape(-1))
    qg = quantize_with_codebook(gate, cb_gu)
    qu = quantize_with_codebook(up, cb_gu)
    qd = quantize_with_codebook(down, cb_down)
    controls.append((
        "shared4_lloyd_codebooks_2bitpacked",
        (qg, qu, qd),
        {
            "payload_bytes": sum(matrix_payload_bytes(m.shape, 2.0) for m in [gate, up, down]),
            "scale_metadata_bytes": 8 * 4,
            "bytes": sum(matrix_payload_bytes(m.shape, 2.0) for m in [gate, up, down]) + 8 * 4,
        },
    ))
    return controls


if __name__ == "__main__":
    main()
