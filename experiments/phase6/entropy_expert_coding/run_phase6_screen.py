#!/usr/bin/env python3
"""CPU-only Phase 6 sensitivity/rate-distortion subset screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402
from phase6_core import (  # noqa: E402
    GROUP,
    apply_group_residual,
    error_summary,
    evaluate_candidate,
    exact_slot_outputs,
    fwht_rows,
    inverse_transform_weight,
    load_layer_activation,
    make_signs,
    make_slots,
    mixture_errors,
    quantize_scalar_candidate,
    routing_probs,
    transform_weight,
    vq_quantize_mats,
    write_json,
)

REPO = "Qwen/Qwen4-35B-A3B"
REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
SEED = 20261209
OUT = ROOT / "results/phase6/entropy_expert_coding"
PHASE5_SELECTED32 = [0, 5, 30, 35, 42, 43, 47, 50, 58, 64, 67, 78, 81, 93, 99, 100, 101, 103, 111, 130, 132, 133, 135, 142, 146, 206, 209, 224, 236, 237, 245, 251]
DOMAINS = ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_bf16_subset(ck: HfStreamingCheckpoint, layer: int, selected: list[int]):
    gateup_name = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    down_name = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    n = len(selected)
    gate = np.empty((n, 512, 2048), dtype=np.float32)
    up = np.empty_like(gate)
    down = np.empty((n, 2048, 512), dtype=np.float32)
    byte_hashes = []
    for out_i, expert in enumerate(selected):
        gu_bytes = ck.cached_first_dim(gateup_name, expert, 1, namespace=f"phase5_l{layer}_gu")
        dn_bytes = ck.cached_first_dim(down_name, expert, 1, namespace=f"phase5_l{layer}_down")
        byte_hashes.append((expert, sha(gu_bytes), sha(dn_bytes)))
        gu = tensor_bytes_to_float32(gu_bytes, "BF16").reshape(1024, 2048)
        dn = tensor_bytes_to_float32(dn_bytes, "BF16").reshape(2048, 512)
        gate[out_i] = gu[:512]
        up[out_i] = gu[512:]
        down[out_i] = dn  # standard orientation: output x input
    return gate, up, down, byte_hashes


def domain_map(rows: int, corpus_path: Path, tokenizer_path: Path, domain_labels_path: Path) -> list[str]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    lines = corpus_path.read_text(errors="ignore").splitlines()
    line_labels = domain_labels_path.read_text().splitlines()
    valid = {"english", "russian", "polish", "math", "python", "javascript", "json_tool"}
    if len(line_labels) != len(lines):
        raise RuntimeError(f"domain label count {len(line_labels)} does not match corpus line count {len(lines)}")
    bad = sorted(set(line_labels) - valid)
    if bad:
        raise RuntimeError(f"unsupported domain labels in {domain_labels_path}: {bad}")
    out = []
    for line, label in zip(lines, line_labels):
        n = len(tok.encode(line, add_special_tokens=False).ids)
        out.extend([label] * (n + 1))  # plus approximate newline token
    if len(out) < rows:
        out.extend(["unknown"] * (rows - len(out)))
    return out[:rows]


def stratified_splits(row_domain: list[str]) -> dict[str, set[int]]:
    splits = {"calibration": set(), "validation": set(), "test": set()}
    for dom in sorted(set(row_domain)):
        rows = [i for i, d in enumerate(row_domain) if d == dom]
        n1 = int(len(rows) * 0.6); n2 = int(len(rows) * 0.8)
        splits["calibration"].update(rows[:n1])
        splits["validation"].update(rows[n1:n2])
        splits["test"].update(rows[n2:])
    return splits


def compute_sensitivity(x: torch.Tensor, slots: dict[str, torch.Tensor], gate, up, down):
    """Router-weighted sensitivity proxies on calibration slots.

    `joint` is the exact diagonal of the first-order routed SwiGLU output error:
    squared error contributions scale with router probability squared. The
    `diag` and `full` entries are projection-local input/hidden covariance
    proxies without the nonlinear down-projection gain; they are comparison
    diagnostics, not deployable codec criteria.
    """
    n = gate.shape[0]
    joint_g = np.zeros_like(gate); joint_u = np.zeros_like(up); joint_d = np.zeros_like(down)
    diag_g = np.zeros_like(gate); diag_u = np.zeros_like(up); diag_d = np.zeros_like(down)
    full_g = np.zeros_like(gate); full_u = np.zeros_like(up); full_d = np.zeros_like(down)
    counts = np.zeros(n, dtype=np.int64)
    with torch.no_grad():
        for e in range(n):
            mask = slots["expert"] == e
            rows = slots["token"][mask]
            counts[e] = len(rows)
            if not len(rows):
                continue
            xe = x[rows]
            # Router mixture error is weighted by p; squared-error sensitivity is weighted by p^2.
            w = (slots["prob"][mask].float() ** 2)[:, None]
            gt = torch.tensor(gate[e]); ut = torch.tensor(up[e]); dt = torch.tensor(down[e])
            g = xe @ gt.T; u = xe @ ut.T
            sig = torch.sigmoid(g); silu = g * sig; dsilu = sig * (1 + g * (1 - sig))
            h = silu * u
            x2 = xe * xe
            hd = (dt * dt).sum(dim=0).numpy()  # per intermediate row
            # Sum over calibration slots; the missing division by the number of
            # corpus rows is a positive constant shared by all experts/weights.
            ag = (((dsilu * u) ** 2) * w).T @ x2
            au = ((silu ** 2) * w).T @ x2
            joint_g[e] = ag.numpy() * hd[:, None]
            joint_u[e] = au.numpy() * hd[:, None]
            hvar = ((h * h) * w).sum(dim=0).numpy()
            joint_d[e] = np.repeat(hvar[None, :], down.shape[1], axis=0)

            # Projection-local diagonal covariance proxy, with the same routed
            # weighting but without nonlinear gains/down-projection coupling.
            xh = (x2 * w).sum(dim=0).numpy()
            diag_g[e] = np.repeat(xh[None, :], gate.shape[1], axis=0)
            diag_u[e] = np.repeat(xh[None, :], gate.shape[1], axis=0)
            diag_d[e] = np.repeat(hvar[None, :], down.shape[1], axis=0)

            # Local full-covariance interaction-mass proxy. It is independent
            # of nonlinear gains so that covariance ranking can be compared
            # with the joint SwiGLU ranking.
            xw = xe * w
            h_in = (xw.T @ xe).numpy()
            colmass = np.abs(h_in).sum(axis=0) / h_in.shape[0]
            full_g[e] = np.repeat(colmass[None, :], gate.shape[1], axis=0)
            full_u[e] = np.repeat(colmass[None, :], gate.shape[1], axis=0)
            hw = h * w
            hh = (hw.T @ h).numpy()
            hmass = np.abs(hh).sum(axis=0) / hh.shape[0]
            full_d[e] = np.repeat(hmass[None, :], down.shape[1], axis=0)
    return [joint_g, joint_u, joint_d], [diag_g, diag_u, diag_d], [full_g, full_u, full_d], counts


def flatten_joint(arrs):
    return [x for arr in arrs for x in arr]


def unflatten_like(flat, gate, up, down):
    # Keep per-expert arrays as views/objects instead of stacking another dense copy.
    n = gate.shape[0]
    return (flat[:n], flat[n:2*n], flat[2*n:3*n])


def group_importance(sens_flat, group=GROUP):
    return np.concatenate([s.reshape(-1, group).sum(axis=1) for s in sens_flat])


def make_widths(importance: np.ndarray, scheme: str) -> np.ndarray:
    ng = len(importance)
    widths = np.ones(ng, dtype=np.uint8)
    order = np.argsort(importance)  # ascending
    if scheme == "uniform1":
        return widths
    if scheme == "uniform2":
        return np.full(ng, 2, dtype=np.uint8)
    if scheme == "uniform3":
        return np.full(ng, 3, dtype=np.uint8)
    if scheme == "mixed112":
        cutoff = int(ng * 0.88); widths[order[cutoff:]] = 2
    elif scheme == "mixed118":
        cutoff = int(ng * 0.82); widths[order[cutoff:]] = 2
    elif scheme == "mixed150":
        cutoff = int(ng * 0.50); widths[order[cutoff:]] = 2
    elif scheme == "mixed200":
        cutoff = int(ng * 0.50); widths[order[cutoff:]] = 3
    else:
        raise ValueError(scheme)
    return widths


def combine_vq_accounts(accs):
    return {
        "payload_bytes": sum(a["payload_bytes"] for a in accs),
        "entropy_stream_bytes": sum(a["entropy_stream_bytes"] for a in accs),
        "entropy_metadata_bytes": sum(a["entropy_metadata_bytes"] for a in accs),
        "widthmap_bytes": 0,
        "scale_min_bytes": 0,
        "offset_bytes": sum(a["offset_bytes"] for a in accs),
        "header_bytes": 4096,
        "extra_bytes": sum(a["extra_bytes"] for a in accs),
        "total_bytes": sum(a["entropy_stream_bytes"] + a["offset_bytes"] + a["extra_bytes"] for a in accs) + 4096,
        "codebook_bytes": sum(a["codebook_bytes"] for a in accs),
        "input_scale_bytes": sum(a.get("input_scale_bytes", 0) for a in accs),
        "entropy_codec": accs[0]["entropy_codec"] if accs else "",
    }


def evaluate_all(name, x, splitslots, refs, gateq, upq, downq, row_domain):
    row = {"method": name}
    for split in ["validation", "test"]:
        pred, metrics = evaluate_candidate(x, splitslots[split], refs[split], gateq, upq, downq, row_domain)
        row[split] = metrics
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--activation-dump", type=Path, default=ROOT / "data/phase5_activation_dump_test")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--domain-labels", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--skip-vq2", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    layer = 0
    dump = args.activation_dump.expanduser()
    x, ids = load_layer_activation(dump, layer)
    rows = len(x)

    ck = HfStreamingCheckpoint(REPO, REV, ROOT / "data/phase5_hf_cache")
    if args.tokenizer is not None:
        tokenizer_path = args.tokenizer.expanduser()
    else:
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    manifest = {}
    manifest_path = dump / "capture_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    if args.corpus is not None:
        corpus_path = args.corpus.expanduser()
    elif (dump / "capture_corpus.txt").exists():
        corpus_path = dump / "capture_corpus.txt"
    elif manifest.get("corpus_path"):
        corpus_path = Path(manifest["corpus_path"]).expanduser()
    elif (ROOT / "data/phase5_mixed_activation_corpus.txt").exists():
        corpus_path = ROOT / "data/phase5_mixed_activation_corpus.txt"
    else:
        corpus_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt"
    corpus_sha256 = sha(corpus_path.read_bytes())
    expected_corpus_sha256 = manifest.get("corpus_sha256")
    if expected_corpus_sha256 and corpus_sha256 != expected_corpus_sha256:
        raise RuntimeError(
            f"corpus hash mismatch for {dump}: capture used sha256 {expected_corpus_sha256}, "
            f"but {corpus_path} has sha256 {corpus_sha256}"
        )
    if args.domain_labels is not None:
        domain_labels_path = args.domain_labels.expanduser()
    elif (dump / "capture_corpus.txt.domains").exists():
        domain_labels_path = dump / "capture_corpus.txt.domains"
    elif manifest.get("domain_labels_path"):
        domain_labels_path = Path(manifest["domain_labels_path"]).expanduser()
    elif Path(str(corpus_path) + ".domains").exists():
        domain_labels_path = Path(str(corpus_path) + ".domains")
    elif corpus_sha256 == "2787edf528c0db8647bb5967a74ae70fa31a36689508052125b76212c8cfa4eb":
        domain_labels_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt.domains"
    else:
        raise RuntimeError(f"no domain labels found for {corpus_path}; provide --domain-labels")
    domain_labels_sha256 = sha(domain_labels_path.read_bytes())
    expected_labels_sha256 = manifest.get("domain_labels_sha256")
    if expected_labels_sha256 and domain_labels_sha256 != expected_labels_sha256:
        raise RuntimeError(
            f"domain label hash mismatch for {dump}: capture used sha256 {expected_labels_sha256}, "
            f"but {domain_labels_path} has sha256 {domain_labels_sha256}"
        )
    row_domain = domain_map(rows, corpus_path, tokenizer_path, domain_labels_path)
    splits = stratified_splits(row_domain)

    router_bytes = ck.cached_first_dim("model.language_model.layers.0.mlp.gate.weight", 0, 256, namespace="phase5_router")
    router = torch.tensor(tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
    probs = routing_probs(x, ids, router)

    # Convenience subset: choose the most frequent members of the already-cached
    # Phase 5 top-32 set using calibration rows only. This is subset construction,
    # not importance-based precision allocation.
    cal_counts = Counter()
    selset = set(PHASE5_SELECTED32)
    for r in sorted(splits["calibration"]):
        for e in ids[r].tolist():
            if int(e) in selset:
                cal_counts[int(e)] += 1
    selected = [e for e, _ in cal_counts.most_common(args.experts)]
    if len(selected) < args.experts:
        raise RuntimeError("insufficient cached expert support")
    print("selected", selected, flush=True)

    gate, up, down, weight_hashes = load_bf16_subset(ck, layer, selected)
    slots = {sp: make_slots(ids, probs, selected, rows) for sp, rows in splits.items()}
    refs = {}
    print("making references", flush=True)
    for sp in splits:
        refs[sp] = exact_slot_outputs(x, slots[sp], gate, up, down)
    joint3, diag3, full3, expert_counts = compute_sensitivity(x, slots["calibration"], gate, up, down)
    mats = flatten_joint([gate, up, down])
    joint = flatten_joint(joint3)
    diag = flatten_joint(diag3)
    full = flatten_joint(full3)
    orig_params = int(sum(m.size for m in mats))
    print("params", orig_params, "slots", {k: len(v["expert"]) for k, v in slots.items()}, flush=True)

    # Sensitivity oracle concentration statistics.
    sens_imp = group_importance(joint)
    total_imp = float(sum(float(x) for x in sens_imp))
    oracle = {"group_mass_fraction": {}, "weight_mass_fraction": {}, "methods": {}, "directions": {}}
    jsorted = np.sort(np.concatenate([s.reshape(-1) for s in joint]))[::-1]
    denom = float(jsorted.sum())
    for frac in [0.01, 0.05, 0.10, 0.20, 0.50]:
        k = max(1, int(len(jsorted) * frac))
        oracle["weight_mass_fraction"][str(frac)] = float(jsorted[:k].sum() / denom)
        kg = max(1, int(len(sens_imp) * frac))
        oracle["group_mass_fraction"][str(frac)] = float(np.sort(sens_imp)[::-1][:kg].sum() / total_imp)
    for name, arr in [("joint_nonlinear_swiglu", joint), ("diagonal_hessian", diag), ("local_full_covariance_proxy", full)]:
        cat = np.concatenate([s.reshape(-1) for s in arr])
        oracle["methods"][name] = {"top5_weight_mass": float(np.sort(cat)[::-1][:max(1, len(cat)//20)].sum() / cat.sum())}
    a = np.log(np.concatenate([s.reshape(-1) for s in joint]) + 1e-30)
    b = np.log(np.concatenate([s.reshape(-1) for s in diag]) + 1e-30)
    c = np.log(np.concatenate([s.reshape(-1) for s in full]) + 1e-30)
    oracle["log_pearson"] = {"joint_vs_diag": float(np.corrcoef(a, b)[0, 1]), "joint_vs_fullcov": float(np.corrcoef(a, c)[0, 1])}
    # Direction concentration of aggregate input covariance on calibration rows.
    rows_cal = torch.tensor(sorted(splits["calibration"]), dtype=torch.long)
    xc = x[rows_cal]
    h_in = (xc.T @ xc / len(xc)).numpy()
    evals = np.linalg.eigvalsh(h_in)[::-1]
    for frac in [0.01, 0.05, 0.10, 0.20, 0.50]:
        k = max(1, int(len(evals) * frac))
        oracle["directions"][str(frac)] = min(1.0, float(evals[:k].sum() / evals.sum()))

    # Empirical oracle perturbation diagnostic on validation rows. This is not a
    # deployable candidate and is not used for training/allocation/tuning. Equal
    # numbers of weights receive exactly the same multiplicative 1% noise; only
    # the ranking used to choose positions changes.
    oracle["perturbation"] = {
        "split": "validation", "noise": "additive N(0, (0.01 global-weight-RMS)^2), same noise values for every selector",
        "fraction": 0.05, "metric": "active-slot relative L2 against unperturbed BF16 expert outputs",
    }
    total_len = sum(m.size for m in mats)
    nsel = max(1, int(total_len * 0.05))
    lengths = [m.size for m in mats]
    starts = np.cumsum([0] + lengths)

    def local_indices(global_idx):
        out = []
        for mi, ln in enumerate(lengths):
            lo, hi = int(starts[mi]), int(starts[mi + 1])
            loc = global_idx[(global_idx >= lo) & (global_idx < hi)] - lo
            out.append(loc.astype(np.int64))
        return out

    rng = np.random.default_rng(SEED + 501)
    random_idx = rng.choice(total_len, size=nsel, replace=False)
    selectors = {"random5pct": random_idx}
    for label, arr in [("joint_top5pct", joint), ("diag_top5pct", diag), ("fullcov_top5pct", full)]:
        cat = np.concatenate([s.reshape(-1) for s in arr])
        selectors[label] = np.argsort(cat)[-nsel:]
    jcat = np.concatenate([s.reshape(-1) for s in joint])
    selectors["joint_bottom5pct"] = np.argsort(jcat)[:nsel]

    global_weight_rms = float(np.sqrt(sum(float((m.astype(np.float64) ** 2).sum()) for m in mats) / total_len))
    val_slots = slots["validation"]
    val_ref = refs["validation"]
    for label, gidx in selectors.items():
        perturbed = []
        locs = local_indices(np.asarray(gidx, dtype=np.int64))
        for mi, mat in enumerate(mats):
            nrng = np.random.default_rng(SEED + 1000 + mi)
            noise = 0.01 * global_weight_rms * nrng.standard_normal(mat.shape).astype(np.float32)
            pm = mat.copy().reshape(-1)
            pm[locs[mi]] += noise.reshape(-1)[locs[mi]]
            perturbed.append(pm.reshape(mat.shape).astype(np.float32))
        pg, pu, pd = unflatten_like(perturbed, gate, up, down)
        pred = exact_slot_outputs(x, val_slots, pg, pu, pd)
        es = error_summary(pred, val_ref)
        oracle["perturbation"][label] = {
            "active_mean": es["mean"], "active_p90": es["p90"], "active_abs_mean": es["abs_mean"], "slots": len(val_slots["expert"]),
        }
        print("oracle", label, es["mean"], flush=True)

    results = []
    representations = {}
    physical = {"scope": "layer0 calibration-frequency convenience subset; original BF16 reference", "original_parameters": orig_params, "candidates": {}}
    imp = group_importance(joint)

    def finish_row(name, dqs, acc, extra=None):
        gq, uq, dq = unflatten_like(dqs, gate, up, down)
        row = evaluate_all(name, x, slots, refs, gq, uq, dq, row_domain)
        total_bytes = int(acc["total_bytes"])
        row["physical_bytes"] = total_bytes
        row["effective_bits_per_original_parameter"] = total_bytes * 8 / orig_params
        row["evidence"] = "MEASURED activation SURROGATE teacher"
        row["accounting"] = acc
        if extra:
            row.update(extra)
        results.append(row)
        if name in {"scalar_uniform1", "vq_d8_k16", "vq_d4_k16"}:
            representations[name] = (dqs, dict(acc))
        physical["candidates"][name] = dict(acc)
        physical["candidates"][name]["total_bytes"] = total_bytes
        physical["candidates"][name]["effective_bits_per_original_parameter"] = row["effective_bits_per_original_parameter"]
        print(name, row["effective_bits_per_original_parameter"], row["validation"]["partial_mixture"]["mean"], flush=True)
        return row

    # Scalar uniform and sensitivity-mixed candidates.
    for scheme in ["uniform1", "uniform2", "uniform3", "mixed112", "mixed118", "mixed150", "mixed200"]:
        widths = make_widths(imp, scheme)
        dqs, acc = quantize_scalar_candidate(mats, widths)
        finish_row(f"scalar_{scheme}", dqs, acc, {"width_scheme": scheme})

    # Shared Hadamard/incoherence transform scalar candidates. Quality is mathematically
    # evaluated after inverse transform; a separate fused-input numerical check is reported.
    signs2048 = make_signs(2048, SEED + 1); signs512 = make_signs(512, SEED + 2)
    tmats = []
    for i, mat in enumerate(mats):
        signs = signs512 if mat.shape[1] == 512 else signs2048
        tmats.append(transform_weight(mat, signs).numpy().astype(np.float32))
    for bits in [1, 2]:
        widths = np.full(len(imp), bits, dtype=np.uint8)
        tdqs, acc = quantize_scalar_candidate(tmats, widths)
        inv = []
        for i, z in enumerate(tdqs):
            signs = signs512 if mats[i].shape[1] == 512 else signs2048
            inv.append(inverse_transform_weight(torch.tensor(z), signs))
        finish_row(f"rht_scalar{bits}", inv, acc, {"transform": "shared deterministic sign-flipped normalized Hadamard"})
    # Fused check on one matrix: xQ @ Z^T equals x @ W_hat^T.
    z = torch.tensor(tmats[0], dtype=torch.float32)
    xt = fwht_rows(x[:4] * signs2048)
    direct = xt @ z.T
    denseinv = torch.tensor(inverse_transform_weight(z, signs2048), dtype=torch.float32)
    dense = x[:4] @ denseinv.T
    physical["rht_fused_numeric_check_max_abs"] = float((direct - dense).abs().max())

    # Shared sensitivity-whitened vector quantization candidates.
    vq_specs = [("vq_d8_k16", 8, 16), ("vq_d4_k16", 4, 16), ("vq_d4_k32", 4, 32), ("vq_d4_k64", 4, 64)]
    if not args.skip_vq2:
        vq_specs.append(("vq_d4_k256", 4, 256))
    for name, dim, k in vq_specs:
        all_dqs, accs = [], []
        for fam, sensfam in [([x for x in gate], [x for x in joint3[0]]), ([x for x in up], [x for x in joint3[1]]), ([x for x in down], [x for x in joint3[2]])]:
            dqsf, accf, cb = vq_quantize_mats(fam, sensfam, dim=dim, k=k, sample_per_mat=1800, seed=SEED + dim + k)
            all_dqs.extend(dqsf); accs.append(accf)
        # vq order is gate/up/down because families were appended in that order.
        finish_row(name, all_dqs, combine_vq_accounts(accs), {"vector_dim": dim, "codebook_size": k})

    # Input-independent VQ control at the central operating point. This isolates
    # whether the columnwise sensitivity transform helps beyond generic VQ.
    all_dqs, accs = [], []
    for fam in [[x for x in gate], [x for x in up], [x for x in down]]:
        ones = [np.ones_like(x, dtype=np.float32) for x in fam]
        dqsf, accf, cb = vq_quantize_mats(fam, ones, dim=4, k=16, sample_per_mat=1800, seed=SEED + 4 + 16)
        all_dqs.extend(dqsf); accs.append(accf)
    finish_row("vq_d4_k16_noscale", all_dqs, combine_vq_accounts(accs), {"vector_dim": 4, "codebook_size": 16, "sensitivity_scaling": "none"})

    # Selective high-precision residual oracle/candidates on compact bases.
    def add_residual(base_method, sens, sens_name, fraction):
        if base_method not in representations:
            raise ValueError(f"missing base representation {base_method}")
        bdqs, bacc = representations[base_method]
        rdqs, racc = apply_group_residual(mats, [x.copy() for x in bdqs], sens, fraction, random_selection=(sens_name == "random"), seed=SEED + 77)
        acc = dict(bacc)
        acc["residual"] = racc
        acc["total_bytes"] = bacc["total_bytes"] + racc["total_bytes"]
        acc["extra_bytes"] = bacc.get("extra_bytes", 0)
        finish_row(f"{base_method}_resid_{sens_name}{int(fraction*100)}pct", rdqs, acc, {"residual_fraction": fraction, "residual_selector": sens_name})

    for sens, sname in [(joint, "joint"), (diag, "diag"), (full, "fullcov")]:
        add_residual("scalar_uniform1", sens, sname, 0.05)
    rng = np.random.default_rng(SEED)
    random_sens = [rng.random(size=m.shape, dtype=np.float32) for m in mats]
    add_residual("scalar_uniform1", random_sens, "random", 0.05)
    # Deployable-style selective residual candidates on the much stronger vector base.
    add_residual("vq_d8_k16", joint, "joint", 0.05)
    add_residual("vq_d4_k16", joint, "joint", 0.01)
    add_residual("vq_d4_k16", joint, "joint", 0.02)
    add_residual("vq_d4_k16", joint, "joint", 0.05)
    add_residual("vq_d4_k16", diag, "diag", 0.05)
    add_residual("vq_d4_k16", random_sens, "random", 0.05)

    # Coverage and leakage audit.
    coverage = {"domains": {}, "experts": {}, "split_rows": {k: len(v) for k, v in splits.items()}, "exact_row_overlap": {}}
    for sp in splits:
        coverage["domains"][sp] = dict(Counter(row_domain[r] for r in splits[sp]))
        counts = Counter(int(e) for e in slots[sp]["expert"].tolist())
        coverage["experts"][sp] = {"min": min(counts.values(), default=0), "median": float(np.median(list(counts.values()))) if counts else 0, "ge32": sum(1 for v in counts.values() if v >= 32), "total_slots": sum(counts.values())}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            coverage["exact_row_overlap"][f"{a}_{b}"] = len(splits[a] & splits[b])

    raw = {
        "seed": SEED, "layer": layer, "selected_experts": selected, "original_parameters": orig_params,
        "weight_hashes": weight_hashes, "router_sha256": sha(router_bytes), "x_sha256": sha(x.numpy().astype(np.float32).tobytes()),
        "ids_sha256": sha(ids.numpy().astype(np.int32).tobytes()), "coverage": coverage,
        "activation_dump_path": str(dump), "corpus_path": str(corpus_path), "corpus_sha256": corpus_sha256,
        "domain_labels_path": str(domain_labels_path), "domain_labels_sha256": domain_labels_sha256,
        "tokenizer_path": str(tokenizer_path), "capture_manifest": manifest,
        "oracle": oracle, "results": results, "wall_time_s": time.time() - t0,
        "validation_use": "validation/test not used for sensitivity, quantization training, bit allocation, residual selection, or tuning",
        "activation_source": "real routed llama.cpp capture from packaged mixed corpus; SURROGATE relative to full BF16 teacher",
    }
    write_json(OUT / "phase6_raw.json", raw)
    write_json(OUT / "SENSITIVITY_ORACLE.json", oracle)
    write_json(OUT / "PHYSICAL_STORAGE.json", physical)

    import csv
    fields = ["method", "physical_bytes", "effective_bits_per_original_parameter"]
    rows_out = []
    for r in results:
        flat = {"method": r["method"], "physical_bytes": r["physical_bytes"], "effective_bits_per_original_parameter": r["effective_bits_per_original_parameter"]}
        for sp in ["validation", "test"]:
            for prefix in ["active", "partial_mixture", "full_mixture"]:
                for metric in ["mean", "median", "p90", "max", "abs_mean", "abs_p90"]:
                    key = f"{sp}_{prefix}_{metric}"
                    flat[key] = r[sp][prefix].get(metric, "")
                    if key not in fields:
                        fields.append(key)
        flat["validation_fullmixture_rows"] = r["validation"]["full_mixture"].get("rows", 0)
        flat["test_fullmixture_rows"] = r["test"]["full_mixture"].get("rows", 0)
        rows_out.append(flat)
    fields += ["validation_fullmixture_rows", "test_fullmixture_rows"]
    with (OUT / "RATE_DISTORTION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
