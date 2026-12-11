#!/usr/bin/env python3
"""Exploratory assignment-aware STE functional QAT within a strict byte ceiling."""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qmoe_gptq_core import batch_gptq_ternary
import qmoe_codec
from run_qmoe_baseline import (
    load_ids, load_bf16_stack, expert_out,
    load_manifest_and_validate_capture, hessian_cache_matches,
)

DUMP = Path(os.environ.get("PHASE5_DUMP", "/home/ubuntu/data/phase5_activation_dump"))
WEIGHTS = Path(os.environ.get("PHASE5_WEIGHTS", "/home/ubuntu/data/phase5_bf16_layer10"))
HCACHE = Path(os.environ.get("PHASE5_HESSIAN_CACHE", "/home/ubuntu/data/phase5_hessian_cache"))
OUT = ROOT / "results/phase5/gpu_functional_qat"
LAYER = 10
EXPERTS = [int(x) for x in os.environ.get("PHASE5_STE_EXPERTS", "216,176,12,164").split(",")]
STEPS = int(os.environ.get("PHASE5_STE_STEPS", "500"))
BATCH_TOKENS = int(os.environ.get("PHASE5_STE_BATCH", "256"))
LR = float(os.environ.get("PHASE5_STE_LR", "0.0001"))


def endpoints(logneg, logpos):
    return -torch.exp(logneg), torch.exp(logpos)


def hard_values(w, logneg, logpos):
    mn, mx = endpoints(logneg, logpos)
    pos = w > (mx.unsqueeze(-1) / 2)
    neg = w < (mn.unsqueeze(-1) / 2)
    return pos, neg, mn, mx


def ste_values(w, logneg, logpos):
    pos, neg, mn, mx = hard_values(w, logneg, logpos)
    hard = pos.float() * mx.unsqueeze(-1) + neg.float() * mn.unsqueeze(-1)
    return hard + (w - w.detach())


def eval_model(xrows, coef, yref_sel, yfull, lat_gu, lat_d, ep, block=512):
    joint = yfull.clone()
    per_expert = {e: [] for e in EXPERTS}
    hard_stats = []
    with torch.no_grad():
        for st in range(0, xrows.shape[0], block):
            xb = xrows[st:st + block]
            cb = coef[st:st + block]
            for si, e in enumerate(EXPERTS):
                gu = ste_values(lat_gu[si], ep[si][0], ep[si][1])
                d = ste_values(lat_d[si], ep[si][2], ep[si][3])
                yq = expert_out(xb, gu, d)
                rows = torch.nonzero(cb[:, si] != 0, as_tuple=False).flatten()
                if len(rows):
                    yr = yref_sel[st:st + block, si]
                    rel = ((yq - yr).norm(dim=1) / yr.norm(dim=1).clamp_min(1e-20))
                    per_expert[e].extend(rel[rows].detach().cpu().numpy().tolist())
                joint[st:st + block] += cb[:, si].reshape(-1, 1) * (yq - yref_sel[st:st + block, si])
        for si in range(len(EXPERTS)):
            pg, ng, _, _ = hard_values(lat_gu[si], ep[si][0], ep[si][1])
            pd, nd, _, _ = hard_values(lat_d[si], ep[si][2], ep[si][3])
            hard_stats.append({
                "gu_nonzero": float((pg | ng).float().mean()), "down_nonzero": float((pd | nd).float().mean()),
            })
    reljoint = (joint - yfull).norm(dim=1) / yfull.norm(dim=1).clamp_min(1e-20)
    return {
        "joint_mean": float(reljoint.mean()), "joint_p90": float(reljoint.quantile(0.9)), "joint_max": float(reljoint.max()),
        "per_expert_mean": {str(e): (float(np.mean(v)) if v else None) for e, v in per_expert.items()},
        "hard_stats": hard_stats,
    }


def codes_from_hard(w, logneg, logpos):
    pos, neg, _, _ = hard_values(w, logneg, logpos)
    return torch.where(neg, 1, torch.where(pos, 2, 0)).to(torch.uint8)


def encode_count(codes, trie):
    arr = codes.detach().cpu().numpy()
    _enc, lens = qmoe_codec.encode_matrix(arr, trie)
    return int(lens.sum())


def enforce_payload(lat_gu, lat_d, ep, target_counts, trie):
    """Zero smallest-magnitude active latent weights until each matrix payload count fits."""
    prune_counts = []
    for si in range(len(EXPERTS)):
        prune_counts.append({"gu": 0, "down": 0})
        for mat_name, lat, a, b, target in [
            ("gu", lat_gu[si], ep[si][0], ep[si][1], target_counts[si]["gu"]),
            ("down", lat_d[si], ep[si][2], ep[si][3], target_counts[si]["down"]),
        ]:
            while True:
                codes = codes_from_hard(lat, a, b)
                count = encode_count(codes, trie)
                if count <= target:
                    break
                pos, neg, _, _ = hard_values(lat, a, b)
                active = pos | neg
                if not active.any():
                    break
                vals = lat.detach().abs()[active]
                k = min(4096, vals.numel())
                thresh = vals.flatten().kthvalue(k).values
                mask = active & (lat.detach().abs() <= thresh)
                lat.data[mask] = 0
                prune_counts[-1][mat_name] += int(mask.sum())
    return prune_counts


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    lambda_sparse = float(os.environ.get("PHASE5_STE_LAMBDA", "10.0"))
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    t0all = time.perf_counter()

    manifest_path, manifest = load_manifest_and_validate_capture()
    posmeta = {}
    for r in manifest["token_ranges"]:
        for p in range(r["content_start"], r["content_end"]):
            posmeta[p] = (r["domain"], r["split"])
    nproc = manifest["processed_positions_if_final_partial_discarded"]
    calpos = np.array([p for p in range(nproc) if posmeta.get(p, ("", ""))[1] == "calibration"], dtype=np.int64)
    valpos = np.array([p for p in range(nproc) if posmeta.get(p, ("", ""))[1] == "validation"], dtype=np.int64)

    xnp = np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048)
    idsnp = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(28)], axis=0)
    xall = torch.tensor(np.array(xnp), device=dev)
    idsall = torch.tensor(idsnp, device=dev, dtype=torch.long)
    router_raw = np.fromfile(WEIGHTS / "layer10_router.bf16.bin", dtype="<u2")
    router = torch.from_numpy(router_raw.copy()).view(torch.bfloat16).reshape(256, 2048).float().to(dev)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits); sm = sm / sm.sum(dim=1, keepdim=True)
    probsall = torch.gather(sm, 1, idsall)
    probsall = probsall / probsall.sum(dim=1, keepdim=True).clamp_min(1e-30)
    xcal = xall[calpos]; xval = xall[valpos]
    idscal = idsall[calpos]; idsval = idsall[valpos]
    probcal = probsall[calpos]; probval = probsall[valpos]

    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).to(dev)
    aux_path = HCACHE / "aux.json"
    if not (HCACHE / "Hgu_fp32.npy").exists() or not (HCACHE / "Hd_fp32.npy").exists() or not aux_path.exists():
        raise RuntimeError("Hessian cache missing; run run_qmoe_baseline.py first")
    aux = json.loads(aux_path.read_text())
    cap = int(4 * (len(calpos) * 8 / 256))
    if not hessian_cache_matches(aux, manifest_path, cap):
        raise RuntimeError("Hessian cache does not match the current capture, corpus manifest and weights; rerun run_qmoe_baseline.py")
    Hgu_cpu = np.load(HCACHE / "Hgu_fp32.npy", mmap_mode="r")
    Hd_cpu = np.load(HCACHE / "Hd_fp32.npy", mmap_mode="r")

    idx = torch.tensor(EXPERTS, device=dev, dtype=torch.long)
    with torch.no_grad():
        Wgu = gateup[idx].float(); Wd = down[idx].float()
        Hgu = torch.tensor(np.stack([Hgu_cpu[e] for e in EXPERTS]), device=dev)
        Hd = torch.tensor(np.stack([Hd_cpu[e] for e in EXPERTS]), device=dev)
        Qgu0, Cgu, Sgu, Zgu, fb1 = batch_gptq_ternary(Wgu, Hgu, percdamp=0.1)
        Qd0, Cd, Sd, Zd, fb2 = batch_gptq_ternary(Wd, Hd, percdamp=0.1)

    sequences, trie = qmoe_codec.build_dictionary()
    target_counts = []
    target_physical = []
    for si, e in enumerate(EXPERTS):
        cg = torch.where(Cgu[si] < 0, 1, torch.where(Cgu[si] > 0, 2, 0)).to(torch.uint8).cpu().numpy()
        cd = torch.where(Cd[si] < 0, 1, torch.where(Cd[si] > 0, 2, 0)).to(torch.uint8).cpu().numpy()
        counts = []
        for arr in [cg[:512], cg[512:], cd]:
            _enc, lens = qmoe_codec.encode_matrix(arr, trie)
            counts.append(int(lens.sum()))
        target_counts.append({"gu": counts[0] + counts[1], "down": counts[2], "matrix_counts": counts})
        bits = sum(16 * c + 32 * (rows + 1) + 32 * rows for c, rows in zip(counts, [512, 512, 2048]))
        bits += (2 * 65536 * 32 + 255) // 256 + (8 * 4096 + 255) // 256
        target_physical.append(bits)

    # Latents initialize at exact untrained GPTQ ternary values.
    lat_gu = [Qgu0[i].detach().clone().requires_grad_() for i in range(len(EXPERTS))]
    lat_d = [Qd0[i].detach().clone().requires_grad_() for i in range(len(EXPERTS))]
    ep = []
    target_rates = []
    for si in range(len(EXPERTS)):
        vals = []
        for scale, zero in [(Sgu[si], Zgu[si]), (Sd[si], Zd[si])]:
            pos = scale.detach().clone().clamp_min(1e-6)
            neg = (-zero.detach()).clone().clamp_min(1e-6)
            vals.extend([torch.log(neg).requires_grad_(), torch.log(pos).requires_grad_()])
        ep.append(tuple(vals))
        target_rates.append({
            "gu": float((Cgu[si] != 0).float().mean()), "down": float((Cd[si] != 0).float().mean()),
        })

    selmask = torch.zeros_like(idscal[:, 0], dtype=torch.bool)
    for e in EXPERTS:
        selmask |= (idscal == e).any(dim=1)
    train_rows = torch.nonzero(selmask, as_tuple=False).flatten()
    N = len(train_rows); S = len(EXPERTS)
    xtrain = xcal[train_rows]
    coef_train = torch.zeros((N, S), device=dev)
    idsub = idscal[train_rows]; psub = probcal[train_rows]
    for si, e in enumerate(EXPERTS):
        coef_train[:, si] = (psub.float() * (idsub == e).float()).sum(dim=1)

    valmask = torch.zeros_like(idsval[:, 0], dtype=torch.bool)
    for e in EXPERTS:
        valmask |= (idsval == e).any(dim=1)
    val_rows = torch.nonzero(valmask, as_tuple=False).flatten()
    xvalsel = xval[val_rows]
    Nv = len(val_rows)
    coef_val = torch.zeros((Nv, S), device=dev)
    idsubv = idsval[val_rows]; psubv = probval[val_rows]
    for si, e in enumerate(EXPERTS):
        coef_val[:, si] = (psubv.float() * (idsubv == e).float()).sum(dim=1)

    with torch.no_grad():
        yref_train = torch.zeros((N, S, 2048), device=dev)
        for st in range(0, N, 512):
            xb = xtrain[st:st + 512]
            for si in range(S):
                yref_train[st:st + 512, si] = expert_out(xb, Wgu[si], Wd[si])
        yref_val = torch.zeros((Nv, S, 2048), device=dev)
        yfull = torch.zeros((Nv, 2048), device=dev)
        for st in range(0, Nv, 512):
            xb = xvalsel[st:st + 512]
            idb = idsubv[st:st + 512]; pb = psubv[st:st + 512]
            for e in range(256):
                mask = idb == e
                rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
                if not len(rows):
                    continue
                coef = (pb.float() * mask.float()).sum(dim=1)[rows]
                yr = expert_out(xb[rows], gateup[e].float(), down[e].float())
                yfull[st + rows] += coef.reshape(-1, 1) * yr
                if e in EXPERTS:
                    si = EXPERTS.index(e)
                    yref_val[st:st + 512, si][rows] = yr
                del yr

    opt = torch.optim.Adam([
        {"params": lat_gu + lat_d, "lr": LR},
        {"params": [p for tup in ep for p in tup], "lr": float(os.environ.get("PHASE5_STE_ENDPOINT_LR", "0.02"))},
    ])
    rng = torch.Generator(device=dev); rng.manual_seed(20261209)
    curve = []
    ttrain0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        perm = torch.randperm(N, device=dev, generator=rng)[:BATCH_TOKENS]
        xb = xtrain[perm]
        cb = coef_train[perm]
        err = torch.zeros((len(perm), 2048), device=dev)
        sparsity = torch.zeros((), device=dev)
        for si in range(S):
            gu = ste_values(lat_gu[si], ep[si][0], ep[si][1])
            d = ste_values(lat_d[si], ep[si][2], ep[si][3])
            yq = expert_out(xb, gu, d)
            err = err + cb[:, si].reshape(-1, 1) * (yq - yref_train[perm, si])
            # Smooth non-zero-rate proxy, penalized only above the untrained rate.
            for lat, a, b, target in [
                (lat_gu[si], ep[si][0], ep[si][1], target_rates[si]["gu"]),
                (lat_d[si], ep[si][2], ep[si][3], target_rates[si]["down"]),
            ]:
                mn, mx = endpoints(a, b)
                thr = ((mx - mn) / 4).clamp_min(1e-8).unsqueeze(-1)
                temp = (thr * 0.1).clamp_min(1e-8)
                soft_rate = torch.sigmoid((lat.abs() - thr) / temp).mean()
                sparsity = sparsity + torch.relu(soft_rate - target) ** 2
        loss = (err.norm(dim=1) ** 2).mean() + lambda_sparse * sparsity
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % 50 == 0:
            curve.append({"step": step, "loss": float(loss.detach()), "sparsity": float(sparsity.detach())})
            print(json.dumps(curve[-1]), flush=True)
    train_s = time.perf_counter() - ttrain0

    # Exact post-training payload enforcement without touching validation.
    prune_counts = enforce_payload(lat_gu, lat_d, ep, target_counts, trie)

    initial_lat_gu = [Qgu0[i].detach() for i in range(S)]
    initial_lat_d = [Qd0[i].detach() for i in range(S)]
    initial_ep = []
    for si in range(S):
        vals = []
        for scale, zero in [(Sgu[si], Zgu[si]), (Sd[si], Zd[si])]:
            vals.extend([torch.log((-zero.detach()).clamp_min(1e-6)), torch.log(scale.detach().clamp_min(1e-6))])
        initial_ep.append(tuple(vals))
    before = eval_model(xvalsel, coef_val, yref_val, yfull, initial_lat_gu, initial_lat_d, initial_ep)
    after = eval_model(xvalsel, coef_val, yref_val, yfull, lat_gu, lat_d, ep)

    rows = []
    for si, e in enumerate(EXPERTS):
        actual_counts = {
            "gu": encode_count(codes_from_hard(lat_gu[si], ep[si][0], ep[si][1]), trie),
            "down": encode_count(codes_from_hard(lat_d[si], ep[si][2], ep[si][3]), trie),
        }
        # Matrix split is unknown after combining gate/up in enforcement target; report conservative concatenated count.
        # Overhead and baseline target are exact. Padding is allowed only to make comparison conservative; never to hide excess.
        actual_payload_bits = 16 * (actual_counts["gu"] + actual_counts["down"])
        target_payload_bits = 16 * (target_counts[si]["gu"] + target_counts[si]["down"])
        rows.append({
            "layer": LAYER, "expert": e, "method": "assignment_aware_ste_functional_qat", "steps": STEPS,
            "batch_tokens": BATCH_TOKENS, "lr": LR, "lambda_sparse": lambda_sparse,
            "baseline_payload_bits": target_payload_bits, "trained_payload_bits": actual_payload_bits,
            "payload_within_baseline": bool(actual_payload_bits <= target_payload_bits),
            "baseline_physical_bits": target_physical[si],
            "trained_effective_physical_bits_padded_to_baseline": target_physical[si] if actual_payload_bits <= target_payload_bits else None,
            "untrained_expert_output_error_mean": before["per_expert_mean"][str(e)],
            "trained_expert_output_error_mean": after["per_expert_mean"][str(e)],
            "untrained_subset_joint_error_mean": before["joint_mean"], "trained_subset_joint_error_mean": after["joint_mean"],
            "untrained_subset_joint_error_p90": before["joint_p90"], "trained_subset_joint_error_p90": after["joint_p90"],
            "gu_nonzero_rate": after["hard_stats"][si]["gu_nonzero"], "down_nonzero_rate": after["hard_stats"][si]["down_nonzero"],
            "pruned_gu_weights": prune_counts[si]["gu"], "pruned_down_weights": prune_counts[si]["down"],
            "evidence_label": "MEASURED exploratory activation SURROGATE teacher",
        })
    with open(OUT / "STE_QAT_RESULTS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    raw = {
        "scope": "exploratory assignment-aware STE QAT; strict payload ceiling enforced by calibration-time deterministic pruning before validation evaluation",
        "experts": EXPERTS, "steps": STEPS, "batch_tokens": BATCH_TOKENS, "lr": LR, "lambda_sparse": lambda_sparse,
        "curve": curve, "before": before, "after": after, "train_seconds": train_s,
        "total_gpu_wall_s": time.perf_counter() - t0all, "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "rows": rows, "fallbacks": fb1 + fb2,
    }
    (OUT / "ste_qat_raw.json").write_text(json.dumps(raw, indent=2) + "\n")
    print(json.dumps({"done": True, "before": before, "after": after, "train_seconds": train_s, "rows": rows}))

if __name__ == "__main__":
    main()
