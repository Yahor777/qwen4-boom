"""Phase 12: pruning-on-top-of-production-quantization rate-distortion.

Evaluates routed-mixture relL2 when experts are pruned FROM the quantized
GSQ-RCO build (not from BF16), at k in 256/224/192/160, with selections:
- frequency (calibration routing frequency)
- influence (frequency * output norm proxy on calibration)
- domain-protected: union of top experts per domain by domain routing mass,
  then fill remaining slots by influence (rare-domain protection)

Bytes are exact GGML type sizes of the per-layer assignment for the build.
Student routing: restricted router (kept rows), softmax, top8, renormalize —
the deployable semantics from Phase 11.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))

from phase6_core import load_layer_activation, routing_probs  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

HID = 2048
INTER = 512


def expert_h(x, g, u):
    z = x @ torch.cat([g, u], 0).T
    return TF.silu(z[:, :INTER]) * z[:, INTER:]


def rel_errors(est, ref):
    return ((est - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)).cpu().numpy()


def summarize(err):
    err = np.asarray(err, dtype=np.float64)
    return {"mean": float(err.mean()), "p90": float(np.quantile(err, 0.9)), "median": float(np.median(err)), "n": int(len(err))}


def load_dequantized(dirpath: Path):
    idx = json.loads((dirpath / "extract_index.json").read_text())
    out = {}
    for name, meta in idx.items():
        buf = np.fromfile(dirpath / meta["file"].replace(".qraw", ".f32"), dtype=np.float32)
        n_in, n_out, n_e = meta["dims"]
        arr = buf.reshape(n_e, n_out, n_in)
        role = "gate" if "gate_exps" in name else "up" if "up_exps" in name else "down"
        key = role
        if role in out:
            raise RuntimeError(f"duplicate {role} tensor in {dirpath}: extraction dirs must be single-layer (got {name})")
        out[key] = torch.from_numpy(np.ascontiguousarray(arr))
        out[key + "_bytes"] = meta["bytes"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="data/phase8_activation_dump_full")
    ap.add_argument("--hf-cache", default="data/phase5_hf_cache")
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--build", default="IQ2_S")
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--ks", default="224,192,160")
    ap.add_argument("--selections", default="frequency,influence,domain")
    ap.add_argument("--outdir", default="results/phase12/moe_quality")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sel_path = outdir / "SELECTED_EXPERTS.json"
    if sel_path.exists():
        sel_path.unlink()  # fresh per invocation: stale entries must not survive reruns with fewer configs
    layer = args.layer

    dump = Path(args.dump)
    x, ids = load_layer_activation(dump, layer)
    rows_total = len(x)
    x = x.float()
    corpus_path = dump / "capture_corpus.txt"
    labels_path = dump / "capture_corpus.txt.domains"
    tokenizer_path = dump / "capture_tokenizer.json"
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    if not tokenizer_path.exists():
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    doc_ids, row_domain, docs, _n, corpus_sha, labels_sha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _assign, rows_by_split, domain_details, _excluded, split_meta = p8.document_splits(doc_ids, row_domain, rows_total)
    if args.max_rows:
        for sp in rows_by_split:
            rows_by_split[sp] = rows_by_split[sp][: args.max_rows]
    cal_rows, val_rows, test_rows = rows_by_split["calibration"], rows_by_split["validation"], rows_by_split["test"]
    eval_rows = sorted(set(cal_rows) | set(val_rows) | set(test_rows))
    pos_index = {r: i for i, r in enumerate(eval_rows)}
    pos_by_split = {name: torch.tensor([pos_index[r] for r in rows if r in pos_index], dtype=torch.long)
                    for name, rows in (("calibration", cal_rows), ("validation", val_rows), ("test", test_rows))}
    xe_all = x[eval_rows].float()
    print(f"eval rows {len(eval_rows)}", flush=True)

    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, HID), dtype=torch.float32)
    probs = torch.tensor(routing_probs(xe_all, ids[eval_rows], router), dtype=torch.float32)
    ids_eval = ids[eval_rows]

    print("loading quantized build + BF16 reference...", flush=True)
    qd = load_dequantized(Path(args.quant_dir))
    qg, qu, qdn = qd["gate"], qd["up"], qd["down"]
    total_bytes = qd["gate_bytes"] + qd["up_bytes"] + qd["down_bytes"]

    gates, ups, downs = {}, {}, {}
    needed = sorted({int(e) for r in eval_rows for e in ids[r].tolist()})
    for e in needed:
        g, u, d, hg, hd = p8.load_bf16_expert(ck, layer, e)
        gates[e] = torch.tensor(np.asarray(g), dtype=torch.float32)
        ups[e] = torch.tensor(np.asarray(u), dtype=torch.float32)
        downs[e] = torch.tensor(np.asarray(d), dtype=torch.float32)

    slots = {}
    for e in sorted(set(needed) | set(range(256))):
        match = torch.as_tensor(ids_eval == e)
        rows_, cols_ = match.nonzero(as_tuple=True)
        if len(rows_):
            slots[e] = {"pos": rows_, "col": cols_, "p": probs[rows_, cols_]}

    print("teacher reference (exact BF16 mixture)...", flush=True)
    ref = torch.zeros(len(eval_rows), HID)
    for e, sl in slots.items():
        if e not in gates:
            continue
        xe = xe_all[sl["pos"]]
        h = expert_h(xe, gates[e], ups[e])
        ref.index_add_(0, sl["pos"], (h @ downs[e].T) * sl["p"].unsqueeze(1))

    # selection statistics on calibration only
    cal_pos = set(pos_by_split["calibration"].tolist())
    freq = Counter()
    mass = Counter()  # sum of routing probabilities per expert on calibration
    infl = Counter()
    dom_mass = {}
    cal_row_domain = {pos_index[r]: row_domain[r] for r in cal_rows if r in pos_index}
    for e, sl in slots.items():
        mask = torch.tensor([int(p) in cal_pos for p in sl["pos"].tolist()])
        if not mask.any():
            continue
        p = sl["p"][mask]
        posc = sl["pos"][mask]
        freq[e] = int(mask.sum())
        mass[e] = float(p.sum())
        xe = xe_all[posc]
        h = expert_h(xe, qg[e], qu[e])
        contrib = ((h @ qdn[e].T) * p.unsqueeze(1)).norm(dim=1)
        infl[e] = float(contrib.sum())
        for pp, pw in zip(posc.tolist(), p.tolist()):
            dom = cal_row_domain.get(pp)
            if dom is not None:
                dom_mass.setdefault(dom, Counter())[e] += pw
    freq_sorted = [e for e, _ in sorted(freq.items(), key=lambda z: (-z[1], z[0]))]
    infl_sorted = [e for e, _ in sorted(infl.items(), key=lambda z: (-z[1], z[0]))]

    def select(sel_name, k):
        if sel_name == "frequency":
            base = freq_sorted
            return sorted((base + [e for e in range(256) if e not in base][:256])[:k])
        if sel_name == "influence":
            base = infl_sorted
            return sorted((base + [e for e in range(256) if e not in base][:256])[:k])
        if sel_name == "domain":
            # protect top experts of each domain: take per-domain top until
            # each domain keeps >=90% of its calibration routing mass when possible
            protected = set()
            for dom, cm in dom_mass.items():
                tot = sum(cm.values())
                acc = 0.0
                for e, m in sorted(cm.items(), key=lambda z: (-z[1], z[0])):
                    if acc >= 0.9 * tot:
                        break
                    protected.add(e)
                    acc += m
            rest = [e for e in infl_sorted if e not in protected]
            fill = [e for e in range(256) if e not in protected and e not in rest]
            kept = sorted(protected)[:k] if len(protected) >= k else sorted(set(protected) | set((rest + fill)[: k - len(protected)]))
            return sorted(kept[:k])
        raise ValueError(sel_name)

    rows_out = []
    domain_retention = {}
    for sel_name in args.selections.split(","):
        for k in [int(v) for v in args.ks.split(",")]:
            kept = select(sel_name, k)
            if len(kept) != k:
                raise RuntimeError(f"selection {sel_name} produced {len(kept)} experts for k={k}")
            kept_set = set(kept)
            # student routing: restricted softmax over kept rows, top8, renorm
            logits = xe_all @ router[kept].T  # rows x k
            topk = min(8, len(kept))
            tv, ti = torch.topk(logits, topk, dim=1)
            sp = torch.softmax(tv, dim=1)
            est = torch.zeros(len(eval_rows), HID)
            for ci in range(topk):
                col_e = ti[:, ci]
                col_p = sp[:, ci]
                for e in set(col_e.tolist()):
                    rows_m = (col_e == e).nonzero(as_tuple=True)[0]
                    if not len(rows_m):
                        continue
                    ge = kept[e]
                    xe = xe_all[rows_m]
                    h = expert_h(xe, qg[ge], qu[ge])
                    est.index_add_(0, rows_m, (h @ qdn[ge].T) * col_p[rows_m].unsqueeze(1))
            for split in ("calibration", "validation", "test"):
                idx = pos_by_split[split]
                err = rel_errors(est[idx], ref[idx])
                summ = summarize(err)
                rows_out.append({
                    "build": args.build, "selection": sel_name, "k": k, "split": split,
                    "expert_bytes_layer": int(total_bytes * k / 256),
                    **{f"rel_{kk}": vv for kk, vv in summ.items()},
                    "evidence_type": "MEASURED_PRUNE_ON_QUANT",
                })
            # domain retention of teacher routing mass (calibration)
            ret = {}
            for dom, cm in dom_mass.items():
                tot = sum(cm.values())
                ret[dom] = sum(m for e, m in cm.items() if e in kept_set) / max(tot, 1e-12)
            domain_retention[f"{sel_name}_k{k}"] = ret
            sel_dump = json.loads(sel_path.read_text()) if sel_path.exists() else {}
            sel_dump[f"{sel_name}_k{k}"] = {"layer": layer, "experts": kept}
            sel_path.write_text(json.dumps(sel_dump, indent=2))
            vr = [r for r in rows_out if r["selection"] == sel_name and r["k"] == k and r["split"] == "validation"][-1]
            print(f"{sel_name} k{k}: val {vr['rel_mean']:.4f} p90 {vr['rel_p90']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            keys = sorted({kk for r in rows_out for kk in r})
            with open(outdir / "PRUNE_PARETO.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in rows_out:
                    w.writerow(r)
            (outdir / "DOMAIN_RETENTION.json").write_text(json.dumps(domain_retention, indent=2))

    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
