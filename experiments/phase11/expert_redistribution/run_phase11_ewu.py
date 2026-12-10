#!/usr/bin/env python3
"""Phase 11 — expert knowledge redistribution (EWU) recovery screen.

Decisive question: can UPDATING the weights of kept experts recover the original
routed mixture function, where Phase 10 fixed-dictionary coefficients could not?

Method ladder (identical k, routing, rows):
  A  prune-only control, no recovery
  B  coordinate-descent ridge least squares on down projection
  C  B + constant-feature augmented down (per-expert output bias)
  D  B then bounded full-batch Adam fine-tune of gate/up/down
  E  D with trainable router mixture weights within fixed top8 selection

Fitting uses calibration-fit rows only. Ridge lambda is selected on a
document-disjoint calibration-holdout split carved from calibration.
Validation/test rows are evaluation only and never enter any fit.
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
import torch.nn.functional as TF

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))

from phase6_core import load_layer_activation, routing_probs  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

torch.set_num_threads(8)

SEED = 20261210
EXPERT_PARAMS = 3 * 2048 * 512
BUDGET_BYTES = 3_940_564_032
HID = 2048
INTER = 512


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def rel_errors(est: torch.Tensor, ref: torch.Tensor) -> np.ndarray:
    num = (est - ref).norm(dim=1)
    den = ref.norm(dim=1).clamp_min(1e-20)
    return (num / den).numpy()


def summarize(err: np.ndarray) -> dict[str, float]:
    if len(err) == 0:
        return {"mean": float("nan"), "p90": float("nan"), "median": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(err)),
        "p90": float(np.quantile(err, 0.9)),
        "median": float(np.median(err)),
        "n": int(len(err)),
    }


def expert_h(xe: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return TF.silu(xe @ gate.T) * (xe @ up.T)


# ---------------- routing / slots ----------------

def student_routing_refill(logits: torch.Tensor, kept: list[int], topk: int):
    """Per-row student experts = top-k among kept by softmax-over-kept probs;
    weights renormalized within the top-k. Returns lists and weight matrix."""
    kept_t = torch.tensor(sorted(kept), dtype=torch.long)
    masked = logits[:, kept_t]
    probs = torch.softmax(masked, dim=1)
    vals, idxs = torch.topk(probs, topk, dim=1)
    vals = vals / vals.sum(dim=1, keepdim=True).clamp_min(1e-30)
    route_lists = [[int(kept_t[i]) for i in row] for row in idxs.tolist()]
    return route_lists, vals


def build_expert_slots(route_lists, weights, kept):
    """Per kept expert: positions (row index into route_lists) and routing weight."""
    per: dict[int, dict[str, list]] = defaultdict(lambda: {"pos": [], "p": [], "col": []})
    kset = set(kept)
    for pos, lst in enumerate(route_lists):
        for c, e in enumerate(lst):
            if e in kset:
                per[e]["pos"].append(pos)
                per[e]["p"].append(float(weights[pos, c]))
                per[e]["col"].append(c)
    out = {}
    for e, d in per.items():
        out[e] = {
            "pos": torch.tensor(d["pos"], dtype=torch.long),
            "p": torch.tensor(d["p"], dtype=torch.float32),
            "col": torch.tensor(d["col"], dtype=torch.long),
        }
    return out


def filter_slots(slots, pos_set: set[int]):
    """Remap slots to a subset of positions. Returns slots indexed into the
    subset's local ordering plus the sorted position list."""
    pos_sorted = sorted(pos_set)
    remap = {p: i for i, p in enumerate(pos_sorted)}
    out = {}
    for e, sl in slots.items():
        mask = [i for i, p in enumerate(sl["pos"].tolist()) if p in pos_set]
        if not mask:
            continue
        idx = torch.tensor(mask, dtype=torch.long)
        out[e] = {
            "pos": torch.tensor([remap[int(sl["pos"][i])] for i in mask], dtype=torch.long),
            "p": sl["p"][idx],
            "col": sl["col"][idx],
        }
    return out, pos_sorted


# ---------------- recovery ----------------

def ridge_solve(H: torch.Tensor, R: torch.Tensor, lam: float, D0: torch.Tensor | None = None) -> torch.Tensor:
    """min_D |H D^T - R|^2 + lam*scale*|D - D0|^2; H (n,f) rows pre-weighted by p.

    The penalty is on deviation from the ORIGINAL down matrix D0, not from zero:
    the update is a corrective delta on top of an already functional expert.
    """
    f = H.shape[1]
    gram = H.T @ H
    scale = torch.diag(gram).mean().clamp_min(1e-12)
    reg = lam * scale + 1e-10
    gram = gram + reg * torch.eye(f)
    rhs = H.T @ R
    sol = torch.linalg.solve(gram, rhs).T
    if D0 is not None:
        # add reg*D0 contribution: solve gram X = rhs + reg*D0^T
        rhs2 = rhs + reg * D0.T
        sol = torch.linalg.solve(gram, rhs2).T
    return sol


def cd_fit_down(
    fit_x, fit_ref, fit_slots, gates, ups, downs_init, lam, sweeps, augment_bias
):
    """Coordinate descent over down matrices on fit rows only. Returns updated
    downs dict and fit-mean-error history."""
    downs = {e: d.clone() for e, d in downs_init.items()}
    if augment_bias:
        for e in list(downs):
            if downs[e].shape[1] == INTER:
                downs[e] = torch.cat([downs[e], torch.zeros(HID, 1)], dim=1)
    d0 = {e: downs[e].clone() for e in downs}
    Hs, XE = {}, {}
    for e, sl in fit_slots.items():
        xe = fit_x[sl["pos"]]
        h = expert_h(xe, gates[e], ups[e])
        if augment_bias:
            h = torch.cat([h, torch.ones(len(h), 1)], dim=1)
        Hs[e] = h * sl["p"].unsqueeze(1)
    M = torch.zeros(len(fit_x), HID)
    contrib = {}
    for e, sl in fit_slots.items():
        c = Hs[e] @ downs[e].T
        contrib[e] = c
        M.index_add_(0, sl["pos"], c)

    def ferr():
        return float(np.mean(rel_errors(M, fit_ref)))

    history = [ferr()]
    for _ in range(sweeps):
        for e in sorted(fit_slots):
            sl = fit_slots[e]
            base = fit_ref[sl["pos"]] - (M[sl["pos"]] - contrib[e])
            d_new = ridge_solve(Hs[e], base, lam, D0=d0[e])
            c_new = Hs[e] @ d_new.T
            M.index_add_(0, sl["pos"], c_new - contrib[e])
            contrib[e] = c_new
            downs[e] = d_new
        history.append(ferr())
    return downs, history


def forward_student(rows_x, slots, gates, ups, downs, augment_bias):
    out = torch.zeros(len(rows_x), HID)
    for e, sl in slots.items():
        if e not in downs:
            continue
        xe = rows_x[sl["pos"]]
        h = expert_h(xe, gates[e], ups[e])
        if augment_bias or downs[e].shape[1] == INTER + 1:
            h = torch.cat([h, torch.ones(len(h), 1)], dim=1)
        c = (h @ downs[e].T) * sl["p"].unsqueeze(1)
        out.index_add_(0, sl["pos"], c)
    return out


def adam_finetune(fit_x, fit_ref, fit_slots, gates, ups, downs_init, kept, steps, lr,
                  train_router, router=None, kept_order=None, slot_cols=None, snap_eval_fn=None):
    # snap_eval_fn(step, pg, pu, pd, rkw) -> None: evaluated at capture time so
    # snapshot tensors never accumulate in memory (7 snapshots x k120 x 3 matrices
    # fp32 ~10 GB OOMed the canonical run).
    """Full-batch Adam fine-tune of gate/up/down for kept experts (method D).

    When train_router (method E), kept-expert router rows are co-trained:
    mixture weights are softmax over the FIXED top8 selection using current
    router logits — a deployable router-matrix update (selection stays fixed,
    only the weights change).
    """
    trainable = [e for e in sorted(fit_slots) if e in gates]
    pg = {e: torch.nn.Parameter(gates[e].clone()) for e in trainable}
    pu = {e: torch.nn.Parameter(ups[e].clone()) for e in trainable}
    pd = {e: torch.nn.Parameter(downs_init[e].clone()) for e in trainable}
    params = list(pg.values()) + list(pu.values()) + list(pd.values())
    rkw = None
    kindex = None
    if train_router:
        assert router is not None and kept_order is not None
        kindex = {e: i for i, e in enumerate(kept_order)}
        rkw = torch.nn.Parameter(router[torch.tensor(kept_order, dtype=torch.long)].clone())
        params.append(rkw)
    opt = torch.optim.Adam(params, lr=lr)
    snap_steps = sorted({1, 5, 10, 20, 40, steps // 2, steps})
    XE = {e: fit_x[sl["pos"]] for e, sl in fit_slots.items()}
    n_rows = len(fit_x)
    rows8 = None
    if train_router:
        rows8 = torch.zeros(n_rows, 8, dtype=torch.long)
        for e, sl in fit_slots.items():
            if e in kindex:
                rows8[sl["pos"], sl["col"]] = kindex[e]
    history = []
    for step in range(steps):
        opt.zero_grad()
        slot_w = {}
        if train_router:
            logits = fit_x @ rkw.T  # (rows, K)
            lg8 = torch.gather(logits, 1, rows8)  # (n, 8)
            w8 = torch.softmax(lg8, dim=1)
            for e, sl in fit_slots.items():
                if e in kindex:
                    slot_w[e] = w8[sl["pos"], sl["col"]]
        contrib_pos = []
        contrib_val = []
        for e, sl in fit_slots.items():
            z = XE[e] @ torch.cat([pg[e], pu[e]], 0).T
            h = TF.silu(z[:, :INTER]) * z[:, INTER:]
            p = slot_w[e] if train_router and e in slot_w else sl["p"]
            c = (h @ pd[e].T) * p.unsqueeze(1)
            contrib_pos.append(sl["pos"])
            contrib_val.append(c)
        out = torch.zeros(n_rows, HID).index_add(0, torch.cat(contrib_pos), torch.cat(contrib_val))
        loss = ((out - fit_ref).norm(dim=1) / fit_ref.norm(dim=1).clamp_min(1e-20)).mean()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
        if (step + 1) in snap_steps and snap_eval_fn is not None:
            with torch.no_grad():
                snap_eval_fn(step + 1, pg, pu, pd, rkw if train_router else None)
        if (step + 1) % 25 == 0:
            print(f"  adam step {step+1}/{steps} loss {float(loss):.4f}", flush=True)
    newg = {e: pg[e].detach().clone() for e in pg}
    newu = {e: pu[e].detach().clone() for e in pu}
    newd = {e: pd[e].detach().clone() for e in pd}
    newrouter = rkw.detach().clone() if train_router else None
    return newg, newu, newd, history, newrouter, None


# ---------------- quantization ----------------

def quantize_matrix_rows(W: torch.Tensor, bits: int):
    """Symmetric per-row scalar quant. Returns (dequantized, scales fp32, packed int arrays)."""
    qmax = (2 ** (bits - 1)) - 1  # bits4->7, bits2->1
    amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / qmax
    scale = scale.half().float()  # MQE1 stores fp16 scales; measure the packed model, not a fp16-inexact one
    q = torch.round(W / scale).clamp(-qmax, qmax).to(torch.int8)
    deq = q.float() * scale
    return deq, scale.squeeze(1), q


def quant_payload_bytes(n_params: int, bits: int) -> int:
    return int(np.ceil(n_params * bits / 8))


# ---------------- main ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--outdir", default=str(ROOT / "results/phase11/expert_redistribution"))
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--ks", default="120,64")
    ap.add_argument("--selections", default="influence,frequency,coverage")
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--lam-grid", default="0.3,3,30")
    ap.add_argument("--adam-steps", type=int, default=100)
    ap.add_argument("--adam-lr", type=float, default=1e-4)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    dump = Path(args.activation_dump)
    manifest = json.loads((dump / "capture_manifest.json").read_text())
    corpus_path = dump / "capture_corpus.txt"
    labels_path = dump / "capture_corpus.txt.domains"
    for path, key in [(corpus_path, "corpus_sha256"), (labels_path, "domain_labels_sha256")]:
        if manifest.get(key):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest[key]:
                raise RuntimeError(f"{path} sha256 mismatch vs manifest")
    tokenizer_path = dump / "capture_tokenizer.json"
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    if not tokenizer_path.exists():
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"

    layer = args.layer
    x, ids = load_layer_activation(dump, layer)
    rows_total = len(x)
    doc_ids, row_domain, docs, _n, corpus_sha, labels_sha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _assign, rows_by_split, domain_details, _excluded, split_meta = p8.document_splits(doc_ids, row_domain, rows_total)
    if args.max_rows:
        for s in rows_by_split:
            rows_by_split[s] = rows_by_split[s][: args.max_rows]

    cal_rows = rows_by_split["calibration"]
    # calibration subsplit must be chunk-indivisible: attention within a chunk means
    # hidden states encode earlier text of the same chunk, so splitting by document
    # alone leaks holdout text into fit rows sharing the chunk.
    cal_chunks = list(rng.permutation(sorted({int(r) // 512 for r in cal_rows})))
    n_hold = max(1, int(round(0.15 * len(cal_chunks))))
    if len(cal_chunks) > 1:
        n_hold = min(n_hold, len(cal_chunks) - 1)
    hold_chunks = set(int(c) for c in cal_chunks[:n_hold])
    fit_rows = sorted(int(r) for r in cal_rows if (int(r) // 512) not in hold_chunks)
    calhold_rows = sorted(int(r) for r in cal_rows if (int(r) // 512) in hold_chunks)
    if not fit_rows:
        # degenerate tiny-capture case: a single calibration chunk cannot split;
        # fall back to fitting on it with lambda selection disabled downstream
        fit_rows = sorted(int(r) for r in cal_rows)
        calhold_rows = []
    val_rows = rows_by_split["validation"]
    test_rows = rows_by_split["test"]
    eval_rows = sorted(set(fit_rows) | set(calhold_rows) | set(val_rows) | set(test_rows))
    print(f"fit {len(fit_rows)} calhold {len(calhold_rows)} val {len(val_rows)} test {len(test_rows)}", flush=True)

    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, HID), dtype=torch.float32)
    orig_probs = routing_probs(x, ids, router)

    # which experts we must download: routed in eval rows (for exact ref) plus frequency candidates
    cal_freq = Counter()
    for r in cal_rows:
        for c in range(ids.shape[1]):
            cal_freq[int(ids[r, c])] += 1
    freq_sorted = [e for e, _ in sorted(cal_freq.items(), key=lambda z: (-z[1], z[0]))]
    maxk = max(int(k) for k in args.ks.split(","))
    routed_needed: set[int] = set()
    for r in eval_rows:
        routed_needed.update(int(e) for e in ids[r].tolist())
    needed = sorted(routed_needed | set(freq_sorted[: maxk + 16]))
    print(f"download union {len(needed)} experts", flush=True)

    gates, ups, downs = {}, {}, {}
    weight_hashes = {}
    for i, e in enumerate(needed):
        g, u, d, hg, hd = p8.load_bf16_expert(ck, layer, e)
        gates[e] = torch.tensor(g, dtype=torch.float32)
        ups[e] = torch.tensor(u, dtype=torch.float32)
        downs[e] = torch.tensor(d, dtype=torch.float32)
        weight_hashes[f"expert_{e}_gu"] = hg
        weight_hashes[f"expert_{e}_down"] = hd
        if (i + 1) % 64 == 0:
            print(f"loaded {i+1}/{len(needed)}", flush=True)

    # exact reference mixture on eval rows, batched per expert
    eval_rows_arr = np.asarray(eval_rows)
    xe_all = x[torch.tensor(eval_rows, dtype=torch.long)]
    ids_eval = ids[torch.tensor(eval_rows, dtype=torch.long)].numpy()
    probs_eval = orig_probs[torch.tensor(eval_rows, dtype=torch.long)].numpy()
    hits: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pos in range(len(eval_rows)):
        for c in range(ids_eval.shape[1]):
            hits[int(ids_eval[pos, c])].append((pos, c))
    ref = torch.zeros(len(eval_rows), HID)
    for e, hl in hits.items():
        if e not in gates:
            continue
        pos_idx = torch.tensor([p for p, _ in hl], dtype=torch.long)
        ps = torch.tensor([float(probs_eval[p, c]) for p, c in hl], dtype=torch.float32)
        xe = xe_all[pos_idx]
        h = expert_h(xe, gates[e], ups[e])
        contrib = (h @ downs[e].T) * ps.unsqueeze(1)
        ref.index_add_(0, pos_idx, contrib)
    print("reference computed", flush=True)

    # logits for student routing
    logits_eval = (xe_all @ router.T)

    # influence scores on calibration rows (bounded samples)
    infl_scores: dict[int, float] = {}
    cal_hits: dict[int, list[tuple[int, float]]] = defaultdict(list)
    cal_pos_of_row = {r: i for i, r in enumerate(eval_rows) if r in set(cal_rows)}
    for pos in range(len(eval_rows)):
        r = eval_rows[pos]
        if r not in set(cal_rows):
            continue
        for c in range(ids_eval.shape[1]):
            cal_hits[int(ids_eval[pos, c])].append((pos, float(probs_eval[pos, c])))
    for e in needed:
        hl = cal_hits.get(e, [])
        if not hl:
            infl_scores[e] = 0.0
            continue
        sub = hl[:300]
        pos_idx = torch.tensor([p for p, _ in sub], dtype=torch.long)
        ps = torch.tensor([p for _, p in sub], dtype=torch.float32)
        h = expert_h(xe_all[pos_idx], gates[e], ups[e])
        contrib_norm = (h @ downs[e].T).norm(dim=1) * ps
        infl_scores[e] = float(cal_freq.get(e, 0)) * float(contrib_norm.mean())

    domain_expert_mass: dict[str, Counter] = defaultdict(Counter)
    for pos in range(len(eval_rows)):
        r = eval_rows[pos]
        if r not in set(cal_rows):
            continue
        d = row_domain[r]
        for c in range(ids_eval.shape[1]):
            domain_expert_mass[d][int(ids_eval[pos, c])] += float(probs_eval[pos, c])

    def select_influence(k):
        order = sorted(needed, key=lambda e: (-infl_scores.get(e, 0.0), e))
        return sorted(order[:k])

    def select_frequency(k):
        return sorted(freq_sorted[:k])

    def select_coverage(k):
        base = sorted(needed, key=lambda e: (-infl_scores.get(e, 0.0), e))
        forced: list[int] = []
        for d in ("math", "python", "javascript", "polish"):
            for e, _m in domain_expert_mass[d].most_common(3):
                if e in needed and e not in forced:
                    forced.append(e)
        kept = list(forced)
        for e in base:
            if len(kept) >= k:
                break
            if e not in kept:
                kept.append(e)
        return sorted(kept[:k])

    sel_fns = {"influence": select_influence, "frequency": select_frequency, "coverage": select_coverage}
    ks = [int(k) for k in args.ks.split(",")]
    methods = args.methods.split(",")
    lam_grid = [float(v) for v in args.lam_grid.split(",")]

    pos_split = {}
    fit_set, ch_set, val_set, test_set = set(fit_rows), set(calhold_rows), set(val_rows), set(test_rows)
    for pos, r in enumerate(eval_rows):
        pos_split[pos] = "calfit" if r in fit_set else "calhold" if r in ch_set else "validation" if r in val_set else "test"
    pos_by_split: dict[str, list[int]] = defaultdict(list)
    for pos, s in pos_split.items():
        pos_by_split[s].append(pos)

    fit_pos_global = pos_by_split["calfit"]
    calhold_pos = pos_by_split["calhold"]

    recovery_rows: list[dict] = []
    for sel_name in args.selections.split(","):
        sel_fn = sel_fns[sel_name]
        for k in ks:
            kept = sel_fn(k)
            rlists, wmats = student_routing_refill(logits_eval, kept, 8)
            slots = build_expert_slots(rlists, wmats, kept)
            slots = {e: sl for e, sl in slots.items() if e in gates and len(sl["pos"]) > 0}
            fit_slots_all, fit_pos_sorted = filter_slots(slots, set(fit_pos_global))
            fit_x = xe_all[fit_pos_sorted]
            # map ref rows for fit positions
            fit_ref = ref[fit_pos_sorted]
            ch_slots, ch_pos_sorted = filter_slots(slots, set(calhold_pos))
            print(f"{sel_name} k{k}: kept {len(kept)}, fit slots experts {len(fit_slots_all)}", flush=True)

            # choose ridge lambda once per config on calhold (cheap, shared across methods)
            lam_init = lam_grid[0]
            if any(m in methods for m in ("D", "E")) and len(lam_grid) > 1:
                ch_slots0, ch_pos0 = filter_slots(slots, set(calhold_pos))
                best_score = None
                for lam in lam_grid:
                    d_try, _h = cd_fit_down(fit_x, fit_ref, fit_slots_all, gates, ups, downs, lam, args.sweeps, False)
                    est0 = torch.zeros(len(ch_pos0), HID)
                    for e, sl in ch_slots0.items():
                        if e not in d_try:
                            continue
                        xe = xe_all[ch_pos0][sl["pos"]]
                        h = expert_h(xe, gates[e], ups[e])
                        est0.index_add_(0, sl["pos"], (h @ d_try[e].T) * sl["p"].unsqueeze(1))
                    sc = float(np.mean(rel_errors(est0, ref[ch_pos0])))
                    if best_score is None or sc < best_score:
                        best_score, lam_init = sc, lam

            for method in methods:
                t_m = time.time()
                newrouter = None
                augment = method == "C"
                g_use = gates
                u_use = ups
                lam_used = float("nan")
                history: list[float] = []
                adam_hist: list[float] = []

                if method == "A":
                    d_use = {e: downs[e].clone() for e in kept if e in downs}
                elif method in ("B", "C"):
                    best_score, best_d, best_lam, best_hist = None, None, None, None
                    for lam in lam_grid:
                        d_try, hist = cd_fit_down(fit_x, fit_ref, fit_slots_all, gates, ups, downs, lam, args.sweeps, augment)
                        # eval on calhold
                        est_ch = torch.zeros(len(ch_pos_sorted), HID)
                        for e, sl in ch_slots.items():
                            if e not in d_try:
                                continue
                            xe = xe_all[ch_pos_sorted][sl["pos"]]
                            h = expert_h(xe, gates[e], ups[e])
                            if augment:
                                h = torch.cat([h, torch.ones(len(h), 1)], dim=1)
                            c = (h @ d_try[e].T) * sl["p"].unsqueeze(1)
                            est_ch.index_add_(0, sl["pos"], c)
                        err_ch = float(np.mean(rel_errors(est_ch, ref[ch_pos_sorted])))
                        if best_score is None or err_ch < best_score:
                            best_score, best_d, best_lam, best_hist = err_ch, d_try, lam, hist
                    d_use, lam_used, history = best_d, best_lam, best_hist
                elif method in ("D", "E"):
                    d0, hist = cd_fit_down(fit_x, fit_ref, fit_slots_all, gates, ups, downs, lam_init, args.sweeps, False)
                    snap_evals = {}
                    kindex_s = {e: i for i, e in enumerate(sorted(kept))}
                    rows8s = torch.zeros(len(eval_rows), 8, dtype=torch.long)
                    for e, sl in slots.items():
                        if e in kindex_s:
                            rows8s[sl["pos"], sl["col"]] = kindex_s[e]

                    def make_snap_eval():
                        def snap_eval(ns, pg, pu, pd, sr):
                            sg = {e: pg[e].detach() for e in pg}
                            su = {e: pu[e].detach() for e in pu}
                            sd = {e: pd[e].detach() for e in pd}
                            g_s = {**gates, **sg}
                            u_s = {**ups, **su}
                            snap_w = {}
                            if sr is not None:
                                w8s = torch.softmax(torch.gather(xe_all @ sr.detach().T, 1, rows8s), dim=1)
                                for e, sl in slots.items():
                                    if e in kindex_s:
                                        snap_w[e] = w8s[sl["pos"], sl["col"]]
                            est_s = torch.zeros(len(eval_rows), HID)
                            for e, sl in slots.items():
                                if e not in sd or e not in g_s:
                                    continue
                                xe = xe_all[sl["pos"]]
                                h = expert_h(xe, g_s[e], u_s[e])
                                pw = snap_w.get(e, sl["p"])
                                c = (h @ sd[e].T) * pw.unsqueeze(1)
                                est_s.index_add_(0, sl["pos"], c)
                            per_split = {}
                            for split in ("calfit", "calhold", "validation", "test"):
                                idx = pos_by_split[split]
                                err = rel_errors(est_s[idx], ref[idx])
                                per_split[split] = summarize(err)
                            snap_evals[ns] = per_split
                        return snap_eval

                    newg, newu, newd, adam_hist, newrouter, _unused = adam_finetune(
                        fit_x, fit_ref, fit_slots_all, gates, ups, d0, kept,
                        steps=args.adam_steps, lr=args.adam_lr, train_router=(method == "E"),
                        router=router, kept_order=sorted(kept), snap_eval_fn=make_snap_eval(),
                    )
                    g_use = {**gates, **newg}
                    u_use = {**ups, **newu}
                    d_use = {e: newd[e] for e in newd}
                    for e in kept:
                        if e in downs and e not in d_use:
                            d_use[e] = downs[e].clone()
                    lam_used = lam_init
                    history = hist
                else:
                    raise ValueError(method)

                # full evaluation per split; method E evaluates with updated router weights
                eval_w = {}
                if newrouter is not None:
                    kindex = {e: i for i, e in enumerate(sorted(kept))}
                    rows8e = torch.zeros(len(eval_rows), 8, dtype=torch.long)
                    for e, sl in slots.items():
                        if e in kindex:
                            rows8e[sl["pos"], sl["col"]] = kindex[e]
                    lg_ev = xe_all @ newrouter.T
                    w8e = torch.softmax(torch.gather(lg_ev, 1, rows8e), dim=1)
                    for e, sl in slots.items():
                        if e in kindex:
                            eval_w[e] = w8e[sl["pos"], sl["col"]]
                est = torch.zeros(len(eval_rows), HID)
                for e, sl in slots.items():
                    if e not in d_use or e not in g_use:
                        continue
                    xe = xe_all[sl["pos"]]
                    h = expert_h(xe, g_use[e], u_use[e])
                    if d_use[e].shape[1] == INTER + 1:
                        h = torch.cat([h, torch.ones(len(h), 1)], dim=1)
                    pw = eval_w.get(e, sl["p"])
                    c = (h @ d_use[e].T) * pw.unsqueeze(1)
                    est.index_add_(0, sl["pos"], c)
                for split in ("calfit", "calhold", "validation", "test"):
                    idx = pos_by_split[split]
                    if not idx:
                        continue
                    err = rel_errors(est[idx], ref[idx])
                    summ = summarize(err)
                    recovery_rows.append({
                        "layer": layer, "selection": sel_name, "k": k, "method": method,
                        "routing": "refill", "split": split, "lambda": lam_used,
                        **{f"rel_{kk}": vv for kk, vv in summ.items()},
                        "fit_history": ";".join(f"{h:.4f}" for h in (history + adam_hist)) if split == "calfit" else "",
                        "runtime_s": round(time.time() - t_m, 2),
                        "evidence_type": "MEASURED_EWU_RECOVERY",
                    })
                if method in ("D", "E") and snap_evals:
                    for ns, per_split in sorted(snap_evals.items()):
                        for split, summ in per_split.items():
                            recovery_rows.append({
                                "layer": layer, "selection": sel_name, "k": k, "method": f"{method}_snap{ns}",
                                "routing": "refill", "split": split, "lambda": lam_used,
                                **{f"rel_{kk}": vv for kk, vv in summ.items()},
                                "fit_history": "", "runtime_s": round(time.time() - t_m, 2),
                                "evidence_type": "MEASURED_EWU_SNAPSHOT",
                            })
                vr = [r for r in recovery_rows if r["selection"] == sel_name and r["k"] == k and r["method"] == method and r["split"] == "validation"]
                print(f"{sel_name} k{k} {method}: val mean {vr[0]['rel_mean']:.4f} p90 {vr[0]['rel_p90']:.4f} ({time.time()-t_m:.0f}s)", flush=True)
                keys_w = sorted({kk for r in recovery_rows for kk in r.keys()})
                with open(outdir / "EWU_RECOVERY.csv", "w", newline="") as f:
                    wcsv = csv.DictWriter(f, fieldnames=keys_w)
                    wcsv.writeheader()
                    for row_ in recovery_rows:
                        wcsv.writerow(row_)

    keys = sorted({kk for r in recovery_rows for kk in r.keys()})
    with open(outdir / "EWU_RECOVERY.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in recovery_rows:
            w.writerow(r)

    audit = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "git_head": git_head(),
        "layer": layer,
        "runtime_seconds": time.time() - t0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "split_counts": {s: len(rows_by_split[s]) for s in rows_by_split},
        "calfit_rows": len(fit_rows),
        "calhold_rows": len(calhold_rows),
        "corpus_sha256": corpus_sha,
        "domain_labels_sha256": labels_sha,
        "weight_hashes": weight_hashes,
        "validation_test_usage": "evaluation only; lambda chosen on document-disjoint calibration-holdout",
    }
    (outdir / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
