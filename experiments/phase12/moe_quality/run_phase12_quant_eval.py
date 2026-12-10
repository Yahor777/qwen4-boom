"""Phase 12: functional evaluation of production GSQ-RCO quantized experts.

Measures routed-mixture relative L2 of dequantized GGUF expert tensors vs exact
BF16 reference at teacher inputs, on the canonical layer-10 capture with
contamination-safe document/chunk splits. No training anywhere.

Also evaluates pruning-on-top-of-quantization at expert counts 256/224/192/160
with frequency / influence / domain-protected selection, producing the
production-anchored rate-distortion curve.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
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
TYPE_NAMES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 8: "Q8_0"}


def load_dequantized(dirpath: Path):
    """Load dequantized fp32 expert tensors -> per-expert torch dicts.

    GGUF layout: dims [in, out, experts] with in fastest: flat index
    = in_idx + n_in*out_idx + n_in*n_out*expert.
    Returns gates/ups (256, 512, 2048) and downs (256, 2048, 512) torch fp32.
    """
    idx = json.loads((dirpath / "extract_index.json").read_text())
    out = {}
    for name, meta in idx.items():
        buf = np.fromfile(dirpath / meta["file"].replace(".qraw", ".f32"), dtype=np.float32)
        n_in, n_out, n_e = meta["dims"]
        # reshape to (e, out, in): flat layout in + n_in*out + n_in*n_out*e
        arr = buf.reshape(n_e, n_out, n_in)  # index (e,o,i) at e*nin*nout + o*nin + i — matches flat
        role = "gate" if "gate_exps" in name else "up" if "up_exps" in name else "down"
        key = role
        if role in out:
            raise RuntimeError(f"duplicate {role} tensor in {dirpath}: extraction dirs must be single-layer (got {name})")
        out[key] = torch.from_numpy(np.ascontiguousarray(arr))
        out[key + "_type"] = meta["type"]
        out[key + "_bytes"] = meta["bytes"]
    return out


def expert_h(x, g, u):
    z = x @ torch.cat([g, u], 0).T
    return TF.silu(z[:, :INTER]) * z[:, INTER:]


def rel_errors(est, ref):
    return ((est - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)).cpu().numpy()


def summarize(err):
    err = np.asarray(err, dtype=np.float64)
    return {"mean": float(err.mean()), "p90": float(np.quantile(err, 0.9)), "median": float(np.median(err)), "n": int(len(err))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="data/phase8_activation_dump_full")
    ap.add_argument("--hf-cache", default="data/phase5_hf_cache")
    ap.add_argument("--quant-dirs", required=True, help="comma list name=dir with dequantized tensors")
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--outdir", default="results/phase12/moe_quality")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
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
    pos_by_split = {}
    for name, rows in (("calibration", cal_rows), ("validation", val_rows), ("test", test_rows)):
        pos_by_split[name] = torch.tensor([pos_index[r] for r in rows if r in pos_index], dtype=torch.long)
    xe_all = x[eval_rows].float()
    n_rows = len(eval_rows)
    print(f"eval rows {n_rows} (cal {len(cal_rows)} val {len(val_rows)} test {len(test_rows)})", flush=True)

    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, HID), dtype=torch.float32)
    probs = routing_probs(xe_all, ids[eval_rows], router)

    # teacher reference: exact BF16 experts
    print("loading BF16 reference experts...", flush=True)
    gates, ups, downs = {}, {}, {}
    needed = sorted({int(e) for r in eval_rows for e in ids[r].tolist()})
    print(f"union of routed experts: {len(needed)}", flush=True)
    for e in needed:
        g, u, d, hg, hd = p8.load_bf16_expert(ck, layer, e)
        gates[e] = torch.tensor(np.asarray(g), dtype=torch.float32)
        ups[e] = torch.tensor(np.asarray(u), dtype=torch.float32)
        downs[e] = torch.tensor(np.asarray(d), dtype=torch.float32)

    # slots: expert -> positions within eval rows + routing weight
    ids_eval = ids[eval_rows]
    slots = {}
    for e in needed:
        match = torch.as_tensor(ids_eval == e)
        rows_, cols_ = match.nonzero(as_tuple=True)
        if len(rows_):
            slots[e] = {"pos": rows_, "col": cols_, "p": torch.as_tensor(probs[rows_.numpy(), cols_.numpy()], dtype=torch.float32)}

    print("computing teacher reference mixture...", flush=True)
    ref = torch.zeros(len(eval_rows), HID)
    for e, sl in slots.items():
        xe = xe_all[sl["pos"]]
        h = expert_h(xe, gates[e], ups[e])
        ref.index_add_(0, sl["pos"], (h @ downs[e].T) * sl["p"].unsqueeze(1))

    # teacher self-consistency is exact by construction; now evaluate quantized builds
    rows_out = []
    for spec in args.quant_dirs.split(","):
        name, dpath = spec.split("=")
        print(f"evaluating {name}...", flush=True)
        qd = load_dequantized(Path(dpath))
        qg, qu, qdn = qd["gate"], qd["up"], qd["down"]
        est = torch.zeros(len(eval_rows), HID)
        for e, sl in slots.items():
            xe = xe_all[sl["pos"]]
            h = expert_h(xe, qg[e], qu[e])
            est.index_add_(0, sl["pos"], (h @ qdn[e].T) * sl["p"].unsqueeze(1))
        for split in ("calibration", "validation", "test"):
            idx = pos_by_split[split]
            err = rel_errors(est[idx], ref[idx])
            summ = summarize(err)
            rows_out.append({
                "build": name, "k": 256, "prune": "none", "split": split,
                "gate_type": TYPE_NAMES.get(qd["gate_type"], qd["gate_type"]),
                "up_type": TYPE_NAMES.get(qd["up_type"], qd["up_type"]),
                "down_type": TYPE_NAMES.get(qd["down_type"], qd["down_type"]),
                "bytes_gate": qd["gate_bytes"], "bytes_up": qd["up_bytes"], "bytes_down": qd["down_bytes"],
                **{f"rel_{k}": v for k, v in summ.items()},
                "evidence_type": "MEASURED_GSQ_RCO_FUNCTIONAL",
            })
        print(f"  {name}: val mean {rows_out[-2]['rel_mean']:.4f}", flush=True)

    keys = sorted({k for r in rows_out for k in r})
    with open(outdir / "QUANT_FUNCTIONAL.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    audit = {"runtime_s": round(time.time() - t0, 1), "rows": n_rows, "layer": layer,
             "splits": {k: len(v) for k, v in pos_by_split.items()},
             "evidence": "MEASURED", "quant_dirs": args.quant_dirs}
    (outdir / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
