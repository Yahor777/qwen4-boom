"""Family B functional evaluation: cluster base + per-expert low-rank delta vs byte-equal independent scalar quantization.

Measures local mixture relL2 on canonical layer-10 capture (contamination-safe splits).
Weight pipeline per projection type (gate/up/down separately):
  cluster: kmeans on flattened fp32 expert weights (calibration-free) or random assignment control
  base: mean of cluster members (fp32 compute) -> quantized at b_b bpw scalar per-row
  delta: W_e - base, rank-r SVD truncated -> factors quantized at b_d bpw
Bytes counted exactly: bases + delta factors + assignments + scales.
Control: independent scalar quantization of each expert at byte-equal budget.
"""
import argparse
import json
import sys
import time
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


def scalar_quant_rows(W, bits, rng=None):
    """per-row symmetric uniform quantization, returns (recon, bytes)."""
    R, C = W.shape
    if bits == 1:
        # sign quantization: qmax would be 0, use mean-abs scaling instead
        scales = np.abs(W).mean(axis=1, keepdims=True)
        scales = np.where(scales == 0, 1e-8, scales)
        recon = np.sign(W) * scales
        nbytes = int(np.ceil(R * C / 8)) + R * 2
        return recon.astype(np.float32), nbytes
    qmax = 2 ** (bits - 1) - 1
    scales = np.abs(W).max(axis=1, keepdims=True) / max(qmax, 1)
    scales = np.where(scales == 0, 1e-8, scales)
    q = np.clip(np.round(W / scales), -qmax, qmax)
    recon = q * scales
    nbytes = int(np.ceil(R * C * bits / 8)) + R * 2  # fp16 scales
    return recon.astype(np.float32), nbytes


def lowrank_delta(D, r):
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r], U[:, :r], S[:r], Vt[:r]


def cluster_assign(X, C, rng, iters=20):
    """simple kmeans on rows of X (E x D)."""
    E = X.shape[0]
    cent = X[rng.choice(E, C, replace=False)].copy()
    for _ in range(iters):
        d2 = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        a = d2.argmin(axis=1)
        for c in range(C):
            m = a == c
            if m.any():
                cent[c] = X[m].mean(axis=0)
    return a


def build_cluster_delta(mats, C, r, b_b, b_d, rng, cluster_mode="kmeans"):
    """mats: (E, R, Ccols) fp32. Returns recon (E,R,Ccols), total_bytes, aux."""
    E, R, Cc = mats.shape
    X = mats.reshape(E, -1)
    if cluster_mode == "kmeans":
        # subsample dims for speed: use random projection to 2048 dims
        if X.shape[1] > 4096:
            proj = rng.normal(size=(X.shape[1], 1024)).astype(np.float32) / 32.0
            a = cluster_assign(X @ proj, C, rng)
        else:
            a = cluster_assign(X, C, rng)
    elif cluster_mode == "random":
        a = rng.randint(0, C, E)
    else:
        raise ValueError(cluster_mode)
    recon = np.zeros_like(mats)
    total_bytes = 2 * E  # assignments, 2 bytes each
    for c in range(C):
        members = np.where(a == c)[0]
        if len(members) == 0:
            continue
        base = mats[members].mean(axis=0)
        bq, nb = scalar_quant_rows(base, b_b)
        total_bytes += nb
        for e in members:
            D = mats[e] - base
            Dr, U, S, Vt = lowrank_delta(D, r)
            # quantize factors: U*S rows? quantize (U*S) per-column-wise as rows of transposed…simplify: quantize U*S and Vt independently
            US = U[:, :r] * S[:r]
            us_q, n1 = scalar_quant_rows(US.T, b_d)  # rows for scale granularity
            vt_q, n2 = scalar_quant_rows(Vt[:r], b_d)
            total_bytes += n1 + n2
            recon[e] = bq + us_q.T @ vt_q
    return recon, total_bytes, {"assignments": a.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--hf-cache", default="data/phase5_hf_cache")
    ap.add_argument("--outdir", default="results/phase13/cluster_delta")
    ap.add_argument("--max-experts", type=int, default=0)
    ap.add_argument("--configs", default="8x32,8x64,16x32,16x64")
    ap.add_argument("--bits-base", type=int, default=4)
    ap.add_argument("--bits-delta", type=int, default=2)
    ap.add_argument("--control-bits", default="1,2")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.RandomState(0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    layer = args.layer
    dump = Path("data/phase8_activation_dump_full")
    x, ids = load_layer_activation(dump, layer)
    rows_total = len(x)
    x = x.float()
    corpus_path = dump / "capture_corpus.txt"
    tokenizer_path = dump / "capture_tokenizer.json"
    labels_path = dump / "capture_corpus.txt.domains"
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    if not tokenizer_path.exists():
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    doc_ids, row_domain, docs, _n, csha, lsha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _a, rows_by_split, _dd, _ex, split_meta = p8.document_splits(doc_ids, row_domain, rows_total)
    if args.max_rows:
        for sp in rows_by_split:
            rows_by_split[sp] = rows_by_split[sp][: args.max_rows]

    union = sorted(set(ids.flatten().tolist()))
    n_load = len(union) if not args.max_experts else min(args.max_experts, len(union))
    union = union[:n_load] if args.max_experts else union
    print(f"loading {len(union)} experts layer {layer}", flush=True)
    experts = {}
    for e in union:
        g, u, d, _h1, _h2 = p8.load_bf16_expert(ck, layer, e)
        experts[e] = {"gate": np.asarray(g, np.float32), "up": np.asarray(u, np.float32), "down": np.asarray(d, np.float32)}
    print("loaded", flush=True)

    # reference functional outputs per expert on all rows where routed
    xe = x  # torch
    results = []
    projs = ("gate", "up", "down")
    n_params_per_expert = 3 * 512 * 2048

    def eval_recon(recon_experts, tag, nbytes):
        """mixture relL2 using student routing on original weights."""
        # reference outputs
        tot_bytes = nbytes
        for split in ("validation", "test", "calibration"):
            rows = rows_by_split[split]
            errs, refs = [], []
            for r in rows:
                xi = xe[r]
                top = ids[r]
                probs = routing_probs(xi.numpy()[None, :], np.array([top]), router)[0]
                ref = torch.zeros(2048)
                est = torch.zeros(2048)
                for j, e in enumerate(top):
                    e = int(e)
                    if e not in experts:
                        continue
                    w = experts[e]
                    gg = torch.from_numpy(w["gate"]) @ xi
                    uu = torch.from_numpy(w["up"]) @ xi
                    act = TF.silu(gg) * uu
                    ref += probs[j] * (torch.from_numpy(w["down"]) @ act)
                    rw = recon_experts[e]
                    gg2 = torch.from_numpy(rw["gate"]) @ xi
                    uu2 = torch.from_numpy(rw["up"]) @ xi
                    act2 = TF.silu(gg2) * uu2
                    est += probs[j] * (torch.from_numpy(rw["down"]) @ act2)
                errs.append((est - ref).norm().item())
                refs.append(ref.norm().item())
            rel = [e_ / max(r_, 1e-12) for e_, r_ in zip(errs, refs)]
            rel = [min(v, 100.0) for v in rel]
            results.append({"config": tag, "split": split, "rel_mean": float(np.mean(rel)),
                            "rel_p90": float(np.quantile(rel, 0.9)), "bytes_per_layer": tot_bytes,
                            "bpw_effective": tot_bytes * 8 / (256 * n_params_per_expert)})
            print(tag, split, round(float(np.mean(rel)), 4), flush=True)

    # router for routing probs
    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase12_router_l{layer}")
    router = p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048)

    # controls: independent scalar quantization at 1 and 2 bits
    for bits in [int(b) for b in args.control_bits.split(",")]:
        recon_e = {}
        tb = 0
        for e in union:
            recon_e[e] = {}
            for p in projs:
                q, nb = scalar_quant_rows(experts[e][p], bits)
                recon_e[e][p] = q
                tb += nb
        # scale bytes to full 256 experts
        tb_full = int(tb * 256 / len(union))
        eval_recon(recon_e, f"control_scalar{bits}", tb_full)
        del recon_e

    # cluster-delta configs
    for cfg in args.configs.split(","):
        C, r = [int(v) for v in cfg.split("x")]
        recon_e = {e: {} for e in union}
        tb = 0
        for p in projs:
            mats = np.stack([experts[e][p] for e in union])
            rec, nb, aux = cluster_assign_build(mats, C, r, args.bits_base, args.bits_delta, rng)
            tb += nb
            for i, e in enumerate(union):
                recon_e[e][p] = rec[i]
            del mats, rec
        tb_full = int(tb * 256 / len(union))
        eval_recon(recon_e, f"cluster{C}_r{r}_b{args.bits_base}d{args.bits_delta}", tb_full)
        del recon_e

    import csv
    with open(outdir / "CLUSTER_DELTA_PARETO.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "split", "rel_mean", "rel_p90", "bytes_per_layer", "bpw_effective"])
        w.writeheader()
        w.writerows(results)
    print("done", time.time() - t0, flush=True)


def cluster_assign_build(mats, C, r, b_b, b_d, rng):
    return build_cluster_delta(mats, C, r, b_b, b_d, rng)


if __name__ == "__main__":
    main()
