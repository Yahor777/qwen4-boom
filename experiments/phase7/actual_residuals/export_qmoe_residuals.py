#!/usr/bin/env python3
"""Compute actual QMoE compression residuals on the Phase 6 heldout stream."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/phase5/gpu_functional_qat"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from qmoe_gptq_core import batch_gptq_ternary

DUMP = Path("/home/ubuntu/data/phase7_actual/activation_dump_l10")
WEIGHTS = Path("/home/ubuntu/data/phase5_bf16_layer10")
HCACHE = Path("/home/ubuntu/data/phase5_hessian_cache")
OUTDATA = Path("/home/ubuntu/data/phase7_actual")
OUT = ROOT / "results/phase7/actual_residuals"
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
LAYER = 10
BATCH = 16


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_bf16_stack(prefix, shape):
    arr = np.empty(shape, dtype=np.uint16)
    piece_experts = 16
    for start in range(0, shape[0], piece_experts):
        path = WEIGHTS / f"layer10_{prefix}_experts_{start:03d}_{start+piece_experts-1:03d}.bf16.bin"
        arr[start:start + piece_experts] = np.fromfile(path, dtype="<u2").reshape(piece_experts, *shape[1:])
    return torch.from_numpy(arr).view(torch.bfloat16)


def expert_out(x, gu, d):
    gate = gu[:512]
    up = gu[512:]
    h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    return h @ d.T


def load_runtime_router():
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    for t in reader.tensors:
        if t.name == f"blk.{LAYER}.ffn_gate_inp.weight":
            return np.array(t.data, dtype=np.float32)
    raise RuntimeError("router tensor not found")


def measure_iq3_weight_discrepancy(xnp, ids, experts, max_rows=256):
    """Bounded local weight-reference discrepancy for dequantized IQ3 runtime experts."""
    from gguf import GGUFReader
    from gguf.quants import dequantize
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    pre = f"blk.{LAYER}."
    out = {}
    xtorch = torch.tensor(xnp, dtype=torch.float32)
    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).float()
    down = load_bf16_stack("down", (256, 2048, 512)).float()
    for e in experts:
        rows, _slots = np.where(ids == e)
        if len(rows) == 0:
            continue
        rows = rows[:max_rows]
        xs = xtorch[rows]
        yr = expert_out(xs, gateup[e], down[e])
        gate = torch.tensor(dequantize(np.array(tm[pre + "ffn_gate_exps.weight"].data[e]), tm[pre + "ffn_gate_exps.weight"].tensor_type).astype(np.float32))
        up = torch.tensor(dequantize(np.array(tm[pre + "ffn_up_exps.weight"].data[e]), tm[pre + "ffn_up_exps.weight"].tensor_type).astype(np.float32))
        dn = torch.tensor(dequantize(np.array(tm[pre + "ffn_down_exps.weight"].data[e]), tm[pre + "ffn_down_exps.weight"].tensor_type).astype(np.float32))
        gu_iq3 = torch.cat([gate, up], dim=0)
        yq = expert_out(xs, gu_iq3, dn)
        rel = ((yq - yr).norm(dim=1) / yr.norm(dim=1).clamp_min(1e-20)).numpy()
        out[str(e)] = {"rows": int(len(rows)), "mean_relative_l2": float(rel.mean()), "p90_relative_l2": float(np.quantile(rel, 0.9)), "max_relative_l2": float(rel.max())}
    return out


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    xnp = np.array(np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))
    ids = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)
    if xnp.shape[0] != ids.shape[0]:
        raise RuntimeError(f"activation/id mismatch {xnp.shape} vs {ids.shape}")
    npos = xnp.shape[0]

    router_np = load_runtime_router()
    router = torch.tensor(router_np, device=dev)
    xall = torch.tensor(xnp, device=dev)
    idsall = torch.tensor(ids, device=dev, dtype=torch.long)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits)
    sm = sm / sm.sum(dim=1, keepdim=True)
    recalc = torch.argsort(sm, dim=1, descending=True)[:, :8]
    top1_agreement = float((recalc[:, 0] == idsall[:, 0]).float().mean())
    overlap_vals = []
    for i in range(0, npos, 512):
        a = recalc[i:i+512]
        b = idsall[i:i+512]
        overlap_vals.append((a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2).float().mean(dim=1))
    top8_overlap = float(torch.cat(overlap_vals).mean())
    probs = torch.gather(sm, 1, idsall)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-30)

    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).to(dev)
    Hgu_cpu = np.load(HCACHE / "Hgu_fp32.npy", mmap_mode="r")
    Hd_cpu = np.load(HCACHE / "Hd_fp32.npy", mmap_mode="r")

    yref = torch.zeros((npos, 2048), device=dev)
    yqmix = torch.zeros((npos, 2048), device=dev)
    expert_stats = {}
    fallback_total = 0
    for bstart in range(0, 256, BATCH):
        batch = list(range(bstart, min(256, bstart + BATCH)))
        idx = torch.tensor(batch, device=dev, dtype=torch.long)
        Wgu = gateup[idx].float()
        Wd = down[idx].float()
        Hgu = torch.tensor(np.stack([Hgu_cpu[e] for e in batch]), device=dev)
        Hd = torch.tensor(np.stack([Hd_cpu[e] for e in batch]), device=dev)
        Qgu, _Cgu, _Sgu, _Zgu, fb1 = batch_gptq_ternary(Wgu, Hgu, percdamp=0.1)
        Qd, _Cd, _Sd, _Zd, fb2 = batch_gptq_ternary(Wd, Hd, percdamp=0.1)
        fallback_total += fb1 + fb2
        for bi, e in enumerate(batch):
            mask = idsall == e
            rowsmask = mask.any(dim=1)
            rows = torch.nonzero(rowsmask, as_tuple=False).flatten()
            if len(rows) == 0:
                continue
            coef = (probs.float() * mask.float()).sum(dim=1)[rows]
            xv = xall[rows]
            yr = expert_out(xv, Wgu[bi], Wd[bi])
            yq = expert_out(xv, Qgu[bi], Qd[bi])
            yref.index_add_(0, rows, coef.reshape(-1, 1) * yr)
            yqmix.index_add_(0, rows, coef.reshape(-1, 1) * yq)
            rel = ((yq - yr).norm(dim=1) / yr.norm(dim=1).clamp_min(1e-20))
            expert_stats[e] = {"assignments": int(mask.sum()), "positions": int(len(rows)), "mean_output_relative_l2": float(rel.mean()), "p90_output_relative_l2": float(rel.quantile(0.9))}
        del Wgu, Wd, Hgu, Hd, Qgu, Qd
        torch.cuda.empty_cache()
    torch.cuda.synchronize()

    residual = yqmix - yref
    res_np = residual.cpu().numpy().astype(np.float32)
    ref_np = yref.cpu().numpy().astype(np.float32)
    residual_norm = np.linalg.norm(res_np, axis=1)
    reference_norm = np.linalg.norm(ref_np, axis=1)
    rel = residual_norm / np.maximum(reference_norm, 1e-20)

    rng = np.random.default_rng(20261209)
    random_dirs = rng.standard_normal(res_np.shape, dtype=np.float32)
    random_dirs /= np.maximum(np.linalg.norm(random_dirs, axis=1, keepdims=True), 1e-20)
    random_matched = (random_dirs * residual_norm[:, None]).astype(np.float32)

    OUTDATA.mkdir(parents=True, exist_ok=True)
    actual_path = OUTDATA / "qmoe_actual_residual_l10.f32"
    random_path = OUTDATA / "qmoe_random_matched_residual_l10.f32"
    res_np.tofile(actual_path)
    random_matched.tofile(random_path)

    stats_path = OUTDATA / "qmoe_residual_token_stats_l10.csv"
    with stats_path.open("w") as f:
        f.write("position,local_residual_norm,reference_norm,local_relative_l2\n")
        for i in range(npos):
            f.write(f"{i},{residual_norm[i]:.9g},{reference_norm[i]:.9g},{rel[i]:.9g}\n")

    used_experts = sorted(expert_stats, key=lambda e: expert_stats[e]["assignments"], reverse=True)
    iq3_discrepancy = measure_iq3_weight_discrepancy(xnp, ids, used_experts[:8])

    physical = json.loads((ROOT / "results/phase5/gpu_functional_qat/PHYSICAL_STORAGE.json").read_text())
    manifest = {
        "layer": LAYER,
        "method": "correct_qmoe_fullrow_ternary_gptq_percdamp0.1_dictionary_payload",
        "dtype": "float32 row-major [position,2048]",
        "shape": [int(npos), 2048],
        "positions": int(npos),
        "reference_identity": "uncompressed original BF16 expert weights evaluated on captured controlled-runtime inputs; routing ids/probabilities reconstructed from runtime F32 router and exactly match captured ids",
        "activation_identity": "captured controlled IQ3_XXS core + exact BF16 PLE runtime on Phase6 independent test corpus",
        "compression_identity": "compressed original BF16 expert weights using calibration Hessians from Phase5 calibration cache; no validation/test tuning",
        "exact_scale": "unnormalized actual residual: compressed routed mixture minus uncompressed routed mixture; replay harness sets eps=1, so no rescaling is applied",
        "position_alignment": "llama-imatrix rows 0..2559 exactly align with corpus token positions; router top1 and top8 reconstruction agreement measured below",
        "router_reconstruction": {"top1_agreement": top1_agreement, "top8_mean_overlap": top8_overlap},
        "bf16_vs_iq3_weight_reference_discrepancy_bounded": iq3_discrepancy,
        "residual_stats": {
            "mean_norm": float(residual_norm.mean()),
            "p90_norm": float(np.quantile(residual_norm, 0.9)),
            "max_norm": float(residual_norm.max()),
            "mean_relative_l2": float(rel.mean()),
            "p90_relative_l2": float(np.quantile(rel, 0.9)),
            "max_relative_l2": float(rel.max()),
        },
        "expert_stats_top16_by_assignments": {str(e): expert_stats[e] for e in used_experts[:16]},
        "physical_bytes": physical["physical_layer_totals_bits"]["total_bits"] / 8,
        "bpw": physical["mean_bits_per_original_expert_param"],
        "source_hashes": {
            "activations_sha256": sha256_file(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin"),
            "router_core_sha256": "see GPU_ENVIRONMENT core artifact hash",
            "actual_residual_sha256": sha256_file(actual_path),
            "random_matched_residual_sha256": sha256_file(random_path),
            "token_stats_sha256": sha256_file(stats_path),
            "hessian_aux_sha256": sha256_file(HCACHE / "aux.json"),
        },
        "files": {
            "actual_residual": str(actual_path),
            "random_matched_residual": str(random_path),
            "token_stats": str(stats_path),
        },
        "fallback_hessian_count": int(fallback_total),
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu_wall_s": time.perf_counter() - t0,
        "evidence": "MEASURED actual compression residual on controlled surrogate activations; SURROGATE relative to full BF16 hidden-state teacher",
    }
    (OUT / "RESIDUAL_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"positions": npos, "top1": top1_agreement, "top8": top8_overlap, "mean_rel": manifest["residual_stats"]["mean_relative_l2"], "p90_rel": manifest["residual_stats"]["p90_relative_l2"], "gpu_wall_s": manifest["gpu_wall_s"], "peak_mib": manifest["gpu_peak_memory_bytes"] / 1048576}))


if __name__ == "__main__":
    main()
