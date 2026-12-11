#!/usr/bin/env python3
"""Phase 11 — physical candidate pipeline: recovery + quantization-aware refit +
real packed expert bytes for one configuration.

Pipeline per (selection, k, method, bits):
  1. recover student expert weights on calibration-fit rows (method B/D as chosen)
  2. quantize gate/up at target bits; recompute hidden features on fit slots
  3. quantization-aware analytic refit of down (exact-linear in D)
  4. quantize down; measure final quantized student vs exact teacher mixture
  5. pack experts with moe_codec; write codec conformance vectors

All hyperparameters from calibration/calhold only; validation/test evaluation only.
"""

from __future__ import annotations

import argparse
import csv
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
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))
sys.path.insert(0, str(ROOT / "experiments/phase11/expert_redistribution"))

import moe_codec  # noqa: E402
import run_phase11_ewu as p11  # noqa: E402
from phase6_core import load_layer_activation, routing_probs  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

torch.set_num_threads(8)
SEED = 20261210
HID, INTER = 2048, 512


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--outdir", default=str(ROOT / "results/phase11/expert_redistribution"))
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--selection", default="influence")
    ap.add_argument("--k", type=int, default=120)
    ap.add_argument("--method", default="B")
    ap.add_argument("--bits-list", default="2,4")
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--qa-lam", type=float, default=30.0)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--pack", action="store_true", help="write packed expert bytes for the layer")
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    # ---- data loading (same as screen) ----
    dump = Path(args.activation_dump)
    manifest = json.loads((dump / "capture_manifest.json").read_text())
    corpus_path = dump / "capture_corpus.txt"
    labels_path = dump / "capture_corpus.txt.domains"
    for path, key in [(corpus_path, "corpus_sha256"), (labels_path, "domain_labels_sha256")]:
        if manifest.get(key):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest[key]:
                raise RuntimeError(f"{path} sha256 mismatch")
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

    cal_rows = rows_by_split["calibration"]
    cal_chunks = list(rng.permutation(sorted({int(r) // 512 for r in cal_rows})))
    n_hold = max(1, min(int(round(0.15 * len(cal_chunks))), len(cal_chunks) - 1))
    hold_chunks = set(int(c) for c in cal_chunks[:n_hold])
    fit_rows = sorted(int(r) for r in cal_rows if (int(r) // 512) not in hold_chunks)
    calhold_rows = sorted(int(r) for r in cal_rows if (int(r) // 512) in hold_chunks)
    if not fit_rows:
        # degenerate tiny-capture case: a single calibration chunk cannot split;
        # fall back to fitting on it with lambda selection disabled downstream
        fit_rows = sorted(int(r) for r in cal_rows)
        calhold_rows = []
    val_rows, test_rows = rows_by_split["validation"], rows_by_split["test"]
    eval_rows = sorted(set(fit_rows) | set(calhold_rows) | set(val_rows) | set(test_rows))

    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, HID), dtype=torch.float32)
    orig_probs = routing_probs(x, ids, router)

    cal_freq = Counter()
    for r in cal_rows:
        for c in range(ids.shape[1]):
            cal_freq[int(ids[r, c])] += 1
    freq_sorted = [e for e, _ in sorted(cal_freq.items(), key=lambda z: (-z[1], z[0]))]
    routed_needed: set[int] = set()
    for r in eval_rows:
        routed_needed.update(int(e) for e in ids[r].tolist())
    needed = sorted(routed_needed | set(freq_sorted[: args.k + 16]))
    print(f"loading {len(needed)} experts", flush=True)
    gates, ups, downs = {}, {}, {}
    for e in needed:
        g, u, d, hg, hd = p8.load_bf16_expert(ck, layer, e)
        gates[e] = torch.tensor(g, dtype=torch.float32)
        ups[e] = torch.tensor(u, dtype=torch.float32)
        downs[e] = torch.tensor(d, dtype=torch.float32)

    eval_rows_t = torch.tensor(eval_rows, dtype=torch.long)
    xe_all = x[eval_rows_t]
    ids_eval = ids[eval_rows_t].numpy()
    probs_eval = orig_probs[eval_rows_t].numpy()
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
        h = p11.expert_h(xe_all[pos_idx], gates[e], ups[e])
        ref.index_add_(0, pos_idx, (h @ downs[e].T) * ps.unsqueeze(1))

    logits_eval = xe_all @ router.T
    infl_scores: dict[int, float] = {}
    cal_hits: dict[int, list[tuple[int, float]]] = defaultdict(list)
    cal_set = set(cal_rows)
    for pos in range(len(eval_rows)):
        if eval_rows[pos] not in cal_set:
            continue
        for c in range(ids_eval.shape[1]):
            cal_hits[int(ids_eval[pos, c])].append((pos, float(probs_eval[pos, c])))
    for e in needed:
        hl = cal_hits.get(e, [])[:300]
        if not hl:
            infl_scores[e] = 0.0
            continue
        pos_idx = torch.tensor([p for p, _ in hl], dtype=torch.long)
        ps = torch.tensor([p for _, p in hl], dtype=torch.float32)
        h = p11.expert_h(xe_all[pos_idx], gates[e], ups[e])
        infl_scores[e] = float(cal_freq.get(e, 0)) * float(((h @ downs[e].T).norm(dim=1) * ps).mean())

    if args.method not in ("A", "B", "C"):
        raise RuntimeError(f"physical pipeline supports methods A/B/C (analytic recovery); got {args.method}")
    if args.selection == "frequency":
        kept = sorted(freq_sorted[: args.k])
    elif args.selection == "influence":
        order = sorted(needed, key=lambda e: (-infl_scores.get(e, 0.0), e))
        kept = sorted(order[: args.k])
    else:
        raise RuntimeError(f"unsupported selection {args.selection}")
    rlists, wmats = p11.student_routing_refill(logits_eval, kept, 8)
    slots = p11.build_expert_slots(rlists, wmats, kept)
    slots = {e: sl for e, sl in slots.items() if e in gates and len(sl["pos"]) > 0}

    pos_split = {}
    fit_set, ch_set, val_set, test_set = set(fit_rows), set(calhold_rows), set(val_rows), set(test_rows)
    for pos, r in enumerate(eval_rows):
        pos_split[pos] = "calfit" if r in fit_set else "calhold" if r in ch_set else "validation" if r in val_set else "test"
    pos_by_split: dict[str, list[int]] = defaultdict(list)
    for pos, s in pos_split.items():
        pos_by_split[s].append(pos)
    fit_slots, fit_pos_sorted = p11.filter_slots(slots, set(pos_by_split["calfit"]))
    fit_x = xe_all[fit_pos_sorted]
    fit_ref = ref[fit_pos_sorted]

    # ---- recovery ----
    if args.method == "A":
        d_rec = {e: downs[e].clone() for e in kept if e in downs}
    else:
        d_rec, hist = p11.cd_fit_down(fit_x, fit_ref, fit_slots, gates, ups, downs, args.lam, args.sweeps, False)
    print("recovery done", flush=True)

    def evaluate(g_use, u_use, d_use):
        est = torch.zeros(len(eval_rows), HID)
        for e, sl in slots.items():
            if e not in d_use:
                continue
            xe = xe_all[sl["pos"]]
            h = p11.expert_h(xe, g_use[e], u_use[e])
            c = (h @ d_use[e].T) * sl["p"].unsqueeze(1)
            est.index_add_(0, sl["pos"], c)
        out = {}
        for split in ("calfit", "calhold", "validation", "test"):
            idx = pos_by_split[split]
            err = p11.rel_errors(est[idx], ref[idx])
            out[split] = p11.summarize(err)
        return out, est

    pareto_rows: list[dict] = []
    # unquantized recovery reference point
    base_eval, _est = evaluate(gates, ups, d_rec)
    for split in base_eval:
        pareto_rows.append({
            "layer": layer, "selection": args.selection, "k": args.k, "method": args.method,
            "bits": 0, "stage": "unquantized_recovered", "split": split,
            **{f"rel_{kk}": vv for kk, vv in base_eval[split].items()},
            "bytes_per_expert": 3 * HID * INTER * 2, "evidence_type": "MEASURED_UNQUANTIZED",
        })

    packed_dir = outdir / f"packed_l{layer}_{args.selection}_k{args.k}_{args.method}"
    codec_vectors: dict[str, np.ndarray] = {}
    for bits in [int(b) for b in args.bits_list.split(",")]:
        # stage 1: quantize gate/up, QA-refit down, quantize down
        g_q, u_q, d_q = {}, {}, {}
        scale_bytes = 0
        payload_bytes = 0
        for e in kept:
            if e not in gates:
                continue
            gd, gs, _gq = p11.quantize_matrix_rows(gates[e], bits)
            ud, us, _uq = p11.quantize_matrix_rows(ups[e], bits)
            g_q[e], u_q[e] = gd, ud
        # QA refit of down with quantized gu on fit rows
        d_qa, hist_qa = p11.cd_fit_down(fit_x, fit_ref, fit_slots, g_q, u_q, d_rec, args.qa_lam, args.sweeps, False)
        for e in kept:
            if e not in d_qa:
                continue
            dd, ds, _dq = p11.quantize_matrix_rows(d_qa[e], bits)
            d_q[e] = dd
        q_eval, _ = evaluate(g_q, u_q, d_q)
        per_expert = moe_codec.expert_total_bytes(bits)
        for split in q_eval:
            pareto_rows.append({
                "layer": layer, "selection": args.selection, "k": args.k, "method": args.method,
                "bits": bits, "stage": "quantized_qa_refit", "split": split,
                **{f"rel_{kk}": vv for kk, vv in q_eval[split].items()},
                "bytes_per_expert": per_expert, "evidence_type": "MEASURED_QUANTIZED_PHYSICAL",
            })
        print(f"bits{bits}: val {q_eval['validation']['mean']:.4f} p90 {q_eval['validation']['p90']:.4f}", flush=True)

        # control: quantized original experts without recovery
        g_q0, u_q0, d_q0 = {}, {}, {}
        for e in kept:
            if e not in gates:
                continue
            g_q0[e], _, _ = p11.quantize_matrix_rows(gates[e], bits)
            u_q0[e], _, _ = p11.quantize_matrix_rows(ups[e], bits)
            d_q0[e], _, _ = p11.quantize_matrix_rows(downs[e], bits)
        c_eval, _ = evaluate(g_q0, u_q0, d_q0)
        for split in c_eval:
            pareto_rows.append({
                "layer": layer, "selection": args.selection, "k": args.k, "method": "A_quant_control",
                "bits": bits, "stage": "quantized_no_recovery", "split": split,
                **{f"rel_{kk}": vv for kk, vv in c_eval[split].items()},
                "bytes_per_expert": per_expert, "evidence_type": "MEASURED_QUANTIZED_CONTROL",
            })

        # real packing for the layer (once, at the smallest bits for candidate A and 4 for B)
        if args.pack:
            packed_dir.mkdir(parents=True, exist_ok=True)
            total = 0
            entries = []
            for e in sorted(kept):
                if e not in g_q:
                    continue
                buf = moe_codec.encode_expert(
                    g_q[e].numpy().astype(np.float32), u_q[e].numpy().astype(np.float32), d_q[e].numpy().astype(np.float32), bits,
                )
                (packed_dir / f"l{layer}_e{e}_b{bits}.mqe").write_bytes(buf)
                total += len(buf)
                entries.append({"expert": e, "bytes": len(buf), "sha256": sha(buf)})
            # codec conformance vectors: first expert roundtrip
            e0 = sorted(kept)[0]
            mats, meta = moe_codec.decode_expert((packed_dir / f"l{layer}_e{e0}_b{bits}.mqe").read_bytes())
            codec_vectors[f"bits{bits}_e0_gate_row0"] = mats["gate"][0][:16]
            codec_vectors[f"bits{bits}_e0_down_row0"] = mats["down"][0][:16]
            (packed_dir / f"PACKED_MANIFEST_b{bits}.json").write_text(json.dumps({
                "layer": layer, "bits": bits, "k": len(entries), "total_bytes": total,
                "format": "MQE1 rowwise-symmetric scalar, fp16 scales", "entries": entries[:8],
                "entries_count": len(entries),
            }, indent=2))
            print(f"packed bits{bits}: {total} bytes for {len(entries)} experts", flush=True)

    pareto_path = outdir / "MOE_PARETO.csv"
    if pareto_path.exists():
        existing = list(csv.DictReader(open(pareto_path)))
        def rowkey(r):
            return tuple(str(r.get(f)) for f in ("layer", "selection", "k", "method", "bits", "stage", "split"))
        newkeys = {rowkey(r) for r in pareto_rows}
        pareto_rows = [r for r in existing if rowkey(r) not in newkeys] + pareto_rows
    keys = sorted({kk for r in pareto_rows for kk in r.keys()})
    with open(pareto_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in pareto_rows:
            w.writerow(r)
    if codec_vectors:
        np.savez(outdir / "CODEC_TEST_VECTORS.npz", **codec_vectors)

    cand_path = outdir / "MOE_CANDIDATE.json"
    if cand_path.exists():
        try:
            combined = json.loads(cand_path.read_text())
        except Exception:
            combined = {"format_version": "1.0", "candidates": {}}
    else:
        combined = {"format_version": "1.0", "candidates": {}}
    if "kept_experts" in combined:
        # legacy flat format: migrate into the nested registry so the top-level
        # list cannot shadow freshly regenerated candidates
        legacy = {f: combined.pop(f) for f in ("layer", "selection", "k", "method", "kept_experts", "budget_bytes_projected_40layers", "note") if f in combined}
        lk = f"l{legacy.get('layer')}_{legacy.get('selection')}_k{legacy.get('k')}_{legacy.get('method')}"
        combined.setdefault("candidates", {}).setdefault(lk, legacy)
    combined.setdefault("candidates", {})
    newtup = (layer, args.selection, args.k, args.method)
    for kx in list(combined["candidates"]):
        c = combined["candidates"][kx]
        if (c.get("layer"), c.get("selection"), c.get("k"), c.get("method")) == newtup:
            del combined["candidates"][kx]
    combined["note"] = "diagnostic candidates; NOT quality-validated (see DECISION.md). kept_experts are layer-10 calibration-derived."
    combined["diagnostic_baseline"] = "quantize-only control rows in MOE_PARETO.csv"
    ckey = f"l{layer}_{args.selection}_k{args.k}_{args.method}"
    combined["candidates"][ckey] = {
        "layer": layer, "selection": args.selection, "k": args.k, "method": args.method,
        "kept_experts": kept,
        "budget_bytes_projected_40layers": {
            str(b): moe_codec.candidate_model_bytes(args.k, int(b)) for b in args.bits_list.split(",")
        },
        "note": "single-layer measured candidate; projection assumes uniform layer quality",
    }
    cand_path.write_text(json.dumps(combined, indent=2))
    print(f"physical done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
