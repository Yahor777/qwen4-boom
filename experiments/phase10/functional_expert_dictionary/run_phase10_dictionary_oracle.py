#!/usr/bin/env python3
"""Phase 10 functional mixture reconstruction and expert dictionary oracle.

Experiment 1/2: can a smaller expert dictionary reconstruct the exact routed
mixture function even with optimal (non-deployable oracle) coefficients?
All selection uses calibration rows only; validation/test are evaluation-only.
Oracle coefficients fitted per-token to exact teacher outputs are explicitly
non-deployable diagnostic evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls as scipy_nnls

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))

from phase6_core import load_layer_activation, routing_probs  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

LAYER = 10
KS = [16, 32, 62, 83, 125, 172]
BUDGET_BYTES = 3_940_564_032
EXPERT_PARAMS = 3 * 2048 * 512
SEED = 20261210
DOMAINS = ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def stratified_probe_rows(rows: list[int], row_domain: list[str], n_target: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_domain[row_domain[r]].append(r)
    chosen = []
    total = sum(len(v) for v in by_domain.values())
    for d in sorted(by_domain):
        quota = max(1, int(round(n_target * len(by_domain[d]) / max(total, 1))))
        pool = sorted(by_domain[d])
        take = rng.choice(pool, size=min(quota, len(pool)), replace=False)
        chosen.extend(int(x) for x in take)
    rng.shuffle(chosen)
    return np.asarray(chosen[:n_target] if len(chosen) > n_target else chosen, dtype=np.int64)


# ---------- oracle coefficient methods ----------

def fit_nnls(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, _ = scipy_nnls(A, y)
    return coef


def fit_simplex(A: np.ndarray, y: np.ndarray, penalty: float = 100.0) -> np.ndarray:
    """Approximate simplex-constrained coefficients via a large-sum penalty row.

    Nonnegativity is exact; sum-to-one is enforced as a strong penalty (100x),
    so the constraint is approximate by design and labeled as such.
    """
    lam = penalty * max(float(np.abs(A).mean()), 1e-6)
    Aa = np.vstack([A, np.full((1, A.shape[1]), lam)])
    ya = np.concatenate([y, [lam]])
    coef, _ = scipy_nnls(Aa, ya)
    s = coef.sum()
    if s > 1e-12:
        coef = coef / s
    return coef


def fit_lstsq(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def fit_omp8(A: np.ndarray, y: np.ndarray, max_atoms: int = 8) -> np.ndarray:
    """Orthogonal matching pursuit with at most max_atoms atoms, final NNLS refit."""
    k = A.shape[1]
    residual = y.astype(np.float64).copy()
    selected: list[int] = []
    coef = np.zeros(k)
    norms = np.maximum((A ** 2).sum(axis=0), 1e-30)
    for _ in range(min(max_atoms, k)):
        corr = (A.T @ residual) / np.sqrt(norms)
        if selected:
            corr[selected] = -np.inf
        j = int(np.argmax(corr))
        if not np.isfinite(corr[j]):
            break
        selected.append(j)
        As = A[:, selected]
        c, _ = scipy_nnls(As, y)
        residual = y - As @ c
    if selected:
        c, _ = scipy_nnls(A[:, selected], y)
        coef[np.asarray(selected)] = c
    return coef


# ---------- dictionary selection (calibration only) ----------

def sel_frequency(scores: dict[int, float], k: int) -> list[int]:
    return [e for e, _ in sorted(scores.items(), key=lambda z: (-z[1], z[0]))[:k]]


def sel_diversity(fingerprints: dict[int, np.ndarray], k: int, seed: int) -> list[int]:
    """Greedy k-center on functional fingerprints (calibration outputs)."""
    experts = sorted(fingerprints)
    fps = np.stack([fingerprints[e] for e in experts])
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(experts)))
    chosen = [first]
    d = np.sum((fps - fps[first]) ** 2, axis=1)
    while len(chosen) < min(k, len(experts)):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.sum((fps - fps[j]) ** 2, axis=1))
    return [experts[i] for i in chosen]


def sel_cooperative(outs: np.ndarray, ref: np.ndarray, k: int) -> list[int]:
    """OMP-MoE-style greedy cooperative selection on calibration rows.

    outs: (n_experts, n_rows, dim) candidate outputs; ref: (n_rows, dim) exact
    mixture.  Atoms are shared across rows; residual is per-row.  Per step pick
    the expert whose outputs best explain the current residual mixture, then
    subtract each row's projection onto that atom (classic shared-ordering OMP,
    linear complexity; no global NNLS refit during selection).
    """
    experts = np.arange(outs.shape[0])
    residual = ref.copy().astype(np.float64)  # (n_rows, dim)
    chosen: list[int] = []
    atom_norms = np.sum(outs ** 2, axis=2) + 1e-30  # (E, R)
    for _ in range(min(k, len(experts))):
        # score: sum over rows of <res, atom>^2 / |atom|^2
        dots = np.einsum("rd,erd->er", residual, outs)
        score = np.sum((dots ** 2) / atom_norms, axis=1)
        if chosen:
            score[np.asarray(chosen)] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        atom = outs[j]  # (R, D)
        proj = (np.sum(residual * atom, axis=1) / np.maximum(np.sum(atom * atom, axis=1), 1e-30))[:, None] * atom
        residual = residual - proj
    return [int(x) for x in chosen]


# ---------- physical accounting ----------

def expert_bytes(bpw: float) -> int:
    """INT-style quantized expert: packed weights plus FP32 per-output-row scales."""
    param_bytes = int(np.ceil(EXPERT_PARAMS * bpw / 8))
    scale_rows = 2 * 512 + 2048
    return param_bytes + scale_rows * 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--outdir", default=str(ROOT / "results/phase10/functional_expert_dictionary"))
    ap.add_argument("--cal-rows", type=int, default=160)
    ap.add_argument("--eval-rows", type=int, default=96)
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dump = Path(args.activation_dump)
    manifest = json.loads((dump / "capture_manifest.json").read_text())
    corpus_path = dump / "capture_corpus.txt"
    if not corpus_path.exists() and manifest.get("corpus_path"):
        corpus_path = Path(manifest["corpus_path"])
    labels_path = dump / "capture_corpus.txt.domains"
    if not labels_path.exists() and manifest.get("domain_labels_path"):
        labels_path = Path(manifest["domain_labels_path"])
    for path, key in [(corpus_path, "corpus_sha256"), (labels_path, "domain_labels_sha256")]:
        if manifest.get(key):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest[key]:
                raise RuntimeError(f"{path} sha256 {digest} does not match capture manifest {manifest[key]}")
    tokenizer_path = dump / "capture_tokenizer.json"
    if not tokenizer_path.exists():
        ck_tok = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
        ck_tok.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck_tok.cache_dir / "small/tokenizer-compat/tokenizer.json"

    x, ids = load_layer_activation(dump, LAYER)
    rows_total = len(x)
    doc_ids, row_domain, docs, _n_offsets, corpus_sha, labels_sha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _assignment, rows_by_split, domain_details, _excluded_starts, split_meta = p8.document_splits(doc_ids, row_domain, rows_total)

    probe = {
        "calibration": stratified_probe_rows(rows_by_split["calibration"], row_domain, args.cal_rows, SEED),
        "validation": stratified_probe_rows(rows_by_split["validation"], row_domain, args.eval_rows, SEED + 1),
        "test": stratified_probe_rows(rows_by_split["test"], row_domain, args.eval_rows, SEED + 2),
    }
    probe_order = np.concatenate([probe["calibration"], probe["validation"], probe["test"]])
    n_rows = len(probe_order)
    split_of_row = {}
    for s in probe:
        for r in probe[s]:
            split_of_row[int(r)] = s

    # Router and probabilities.
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{LAYER}.mlp.gate.weight", 0, 256, namespace=f"phase10_router_l{LAYER}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
    probs = routing_probs(x, ids, router)

    # Reference evaluation needs every expert routed in probe rows.  Dictionary
    # selection must not depend on held-out routes, so the selection candidate
    # pool is built from calibration rows only; the download set additionally
    # includes calibration-derived frequency candidates that may never route in
    # probe rows.
    probe_routed = set()
    cal_routed = set()
    for r in probe_order:
        probe_routed.update(int(e) for e in ids[int(r)].tolist())
    for r in probe["calibration"]:
        cal_routed.update(int(e) for e in ids[int(r)].tolist())
    cal_freq_all = Counter()
    for r in rows_by_split["calibration"]:
        for c in range(ids.shape[1]):
            cal_freq_all[int(ids[int(r), c])] += 1
    freq_scores_full = {e: float(cal_freq_all.get(e, 0)) for e in range(256)}
    freq_preorder = sel_frequency(freq_scores_full, max(KS) * 2)
    needed = sorted(probe_routed | set(freq_preorder) | cal_routed)
    print(f"probe rows {n_rows}, probe-routed experts {len(probe_routed)}, download union {len(needed)}", flush=True)

    # Download and evaluate.
    xe = x[torch.tensor(probe_order, dtype=torch.long)].numpy().astype(np.float32)  # (R, 2048)
    outputs: dict[int, np.ndarray] = {}
    weight_hashes: dict[str, str] = {}
    for i, e in enumerate(needed):
        gate, up, down, hg, hd = p8.load_bf16_expert(ck, LAYER, e)
        weight_hashes[f"expert_{e}_gate_up"] = hg
        weight_hashes[f"expert_{e}_down"] = hd
        g = xe @ gate.T.astype(np.float32)
        u = xe @ up.T.astype(np.float32)
        h = (g / (1.0 + np.exp(-g))) * u  # silu(g)*u in fp32
        outputs[e] = (h @ down.T.astype(np.float32)).astype(np.float32)
        if (i + 1) % 32 == 0:
            print(f"evaluated {i+1}/{len(needed)}", flush=True)
    print("expert evaluation done", flush=True)

    # Exact reference mixture and router weights per probe row.
    ref = np.zeros((n_rows, 2048), dtype=np.float64)
    routed_weights: list[dict[int, float]] = []
    for i, r in enumerate(probe_order):
        rr = int(r)
        w = {}
        for c in range(ids.shape[1]):
            e = int(ids[rr, c])
            w[e] = w.get(e, 0.0) + float(probs[rr, c])
        routed_weights.append(w)
        for e, p in w.items():
            ref[i] += p * outputs[e][i].astype(np.float64)
    ref32 = ref.astype(np.float32)

    # Calibration statistics for selection.
    cal_pos = np.arange(0, len(probe["calibration"]))
    # frequency over ALL calibration rows (cheap, ids already in memory); computed above.
    freq = cal_freq_all
    freq_scores = {e: float(freq.get(e, 0)) for e in needed}

    # output influence: frequency times mean routed output norm on calibration probe rows.
    infl_scores = {}
    for e in needed:
        rows_hit = [i for i in cal_pos if e in routed_weights[i]]
        if rows_hit:
            mean_norm = float(np.mean([np.linalg.norm(outputs[e][i]) * routed_weights[i][e] for i in rows_hit]))
        else:
            mean_norm = 0.0
        infl_scores[e] = float(freq.get(e, 0)) * mean_norm

    # functional fingerprints: concatenated outputs on the first 32 calibration probe rows, L2-normalized.
    fp_rows = cal_pos[:32]
    fingerprints = {}
    for e in needed:
        fp = outputs[e][fp_rows].reshape(-1).astype(np.float64)
        n = np.linalg.norm(fp)
        fingerprints[e] = fp / max(n, 1e-30)

    # cooperative greedy on calibration rows (candidates restricted to `needed`).
    cal_candidates = sorted(cal_routed)
    outs_cal = np.stack([outputs[e][cal_pos] for e in cal_candidates]).astype(np.float64)  # (E, Rcal, 2048)
    ref_cal = ref[cal_pos].astype(np.float64)
    coop_order = sel_cooperative(outs_cal, ref_cal, max(KS))
    coop_experts = [cal_candidates[i] for i in coop_order]

    freq_order = sel_frequency(freq_scores_full, max(KS) * 2)
    infl_order = sel_frequency({e: infl_scores.get(e, 0.0) for e in cal_routed}, max(KS) * 2)
    random_pool = sorted(cal_routed)
    random_order = list(np.random.default_rng(SEED).permutation(random_pool))[: max(KS) * 2]

    selections = {
        "frequency": freq_order,
        "output_influence": infl_order,
        "cooperative_omp": coop_experts,
        "diversity_kcenter": sel_diversity({e: fingerprints[e] for e in cal_routed if e in fingerprints}, max(KS), SEED),
        "random_control": [int(x) for x in random_order],
    }

    # Save similarity data: pairwise cosine of fingerprints for selected experts (bounded export).
    sim_rows = []
    sel_for_sim = sorted(set(freq_order[:32]) | set(coop_experts[:32]))
    for i, e1 in enumerate(sel_for_sim):
        for e2 in sel_for_sim[i + 1:]:
            sim_rows.append({
                "layer": LAYER, "expert_a": e1, "expert_b": e2,
                "fingerprint_cosine": float(np.dot(fingerprints[e1], fingerprints[e2])),
                "frequency_a": freq.get(e1, 0), "frequency_b": freq.get(e2, 0),
                "evidence_type": "MEASURED_ORACLE_SURROGATE_CAPTURE",
            })
    with open(outdir / "EXPERT_FUNCTION_SIMILARITY.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(sim_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(sim_rows)

    # ---------- oracle evaluation ----------
    eval_pos = {
        "validation": np.arange(len(probe["calibration"]), len(probe["calibration"]) + len(probe["validation"])),
        "test": np.arange(len(probe["calibration"]) + len(probe["validation"]), n_rows),
    }
    methods = ["restricted_router", "renormalized_router", "nnls_full", "simplex_penalty", "omp8_nnls", "lstsq_unconstrained"]
    oracle_rows = []
    for sel_name, order in selections.items():
        for k in KS:
            # Control cost: full method set only for k in {62, 125}; otherwise core methods.
            if k in (62, 125):
                meth_list = methods
            else:
                meth_list = ["restricted_router", "renormalized_router", "nnls_full", "omp8_nnls"]
            if sel_name in ("diversity_kcenter", "random_control") and k not in (62, 125):
                continue
            S = order[:k]
            if len(S) < k:
                continue
            Sidx = {e: j for j, e in enumerate(S)}
            for split, positions in eval_pos.items():
                rels = {m: [] for m in meth_list}
                for i in positions:
                    y = ref[i]
                    ynorm = max(float(np.linalg.norm(y)), 1e-30)
                    A = np.stack([outputs[e][i] for e in S], axis=1).astype(np.float64)  # (2048, k)
                    for m in meth_list:
                        if m == "restricted_router":
                            yh = np.zeros(2048)
                            for e, p in routed_weights[i].items():
                                if e in Sidx:
                                    yh += p * outputs[e][i].astype(np.float64)
                        elif m == "renormalized_router":
                            yh = np.zeros(2048)
                            tot = sum(p for e, p in routed_weights[i].items() if e in Sidx)
                            for e, p in routed_weights[i].items():
                                if e in Sidx:
                                    yh += (p / max(tot, 1e-30)) * outputs[e][i].astype(np.float64)
                        elif m == "nnls_full":
                            coef = fit_nnls(A, y)
                            yh = A @ coef
                        elif m == "simplex_penalty":
                            coef = fit_simplex(A, y)
                            yh = A @ coef
                        elif m == "omp8_nnls":
                            coef = fit_omp8(A, y, 8)
                            yh = A @ coef
                        else:
                            coef = fit_lstsq(A, y)
                            yh = A @ coef
                        rels[m].append(float(np.linalg.norm(y - yh) / ynorm))
                for m in meth_list:
                    arr = np.asarray(rels[m])
                    oracle_rows.append({
                        "layer": LAYER, "selection": sel_name, "k": k, "method": m, "split": split,
                        "sample_count": len(arr),
                        "relative_l2_mean": float(arr.mean()), "relative_l2_p50": float(np.quantile(arr, 0.5)),
                        "relative_l2_p90": float(np.quantile(arr, 0.9)), "relative_l2_p99": float(np.quantile(arr, 0.99)),
                        "evidence_type": "MEASURED_ORACLE_NONDEPLOYABLE_SURROGATE_CAPTURE",
                    })
            print(f"done {sel_name} k={k}", flush=True)

    with open(outdir / "MIXTURE_ORACLE.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(oracle_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(oracle_rows)

    # ---------- selection comparison export ----------
    sel_rows = []
    for name, order in selections.items():
        for rank_pos, e in enumerate(order[: max(KS)]):
            sel_rows.append({
                "layer": LAYER, "selection": name, "rank_position": rank_pos, "expert": e,
                "frequency": freq.get(e, 0), "influence_score": infl_scores.get(e, 0.0),
                "selection_data": "calibration_only", "evidence_type": "MEASURED_ORACLE_SURROGATE_CAPTURE",
            })
    with open(outdir / "DICTIONARY_SELECTION.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(sel_rows)

    # ---------- physical accounting ----------
    per_layer_budget = BUDGET_BYTES / 40
    packed_rows = []
    for bpw in [2.0, 3.0, 4.0]:
        eb = expert_bytes(bpw)
        max_e = int(per_layer_budget // eb)
        for k in KS + [max_e]:
            total = 40 * k * eb
            packed_rows.append({
                "bpw": bpw, "k_per_layer": k, "bytes_per_expert_incl_fp32_row_scales": eb,
                "total_bytes_40_layers": total, "fits_budget": bool(total <= BUDGET_BYTES),
                "budget_bytes": BUDGET_BYTES, "max_experts_per_layer_at_bpw": max_e,
                "note": "expert payload only; router/metadata/extra indices additional",
                "evidence_type": "ANALYTICAL",
            })
    with open(outdir / "PACKED_RATE_DISTORTION.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(packed_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(packed_rows)

    layout = {
        "budget_bytes_total": BUDGET_BYTES, "per_layer_budget_bytes": per_layer_budget,
        "expert_params": EXPERT_PARAMS,
        "per_expert_bytes": {str(b): expert_bytes(float(b)) for b in [2.0, 3.0, 4.0]},
        "coordinator_uniform_maximums_no_metadata": {"2.0bpw": 125, "2.0625bpw": 121, "3bpw": 83, "4bpw": 62},
        "assumption": "router weights unchanged and not compressed here; indices/routing changes extra",
        "evidence_type": "ANALYTICAL",
    }
    (outdir / "PHYSICAL_LAYOUT.json").write_text(json.dumps(layout, indent=2) + "\n")

    audit = {
        "script": str(Path(__file__).relative_to(ROOT)), "git_head": git_head(),
        "runtime_seconds": time.time() - t0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "python": platform.python_version(), "layer": LAYER,
        "probe_rows": {s: len(probe[s]) for s in probe},
        "split_counts": {s: len(rows_by_split[s]) for s in rows_by_split},
        "split_metadata": split_meta,
        "union_experts": len(needed), "needed_experts": needed,
        "selection_candidate_rule": "dictionary candidates derive from calibration rows only; validation/test routes never influence selection",
        "weight_hashes": weight_hashes,
        "router_sha256": sha(router_bytes),
        "capture_manifest": manifest, "corpus_sha256": corpus_sha, "domain_labels_sha256": labels_sha,
        "calibration_use": "probe rows: exact outputs for reference/dictionary selection/oracle training only; selection statistics use calibration rows exclusively",
        "validation_test_use": "evaluation rows only; no coefficient, selection, threshold or hyperparameter fitting",
        "oracle_non_deployable": "per-token coefficients are fitted to exact teacher outputs and are diagnostic only",
        "activation_source_limitation": "surrogate GGUF capture, not full-BF16 teacher",
        "evidence_type": "MEASURED_ORACLE_NONDEPLOYABLE_SURROGATE_CAPTURE",
    }
    (outdir / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
