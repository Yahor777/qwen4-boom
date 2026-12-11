#!/usr/bin/env python3
"""Compute simple direct-quantization expert residuals for a downstream rate-distortion curve."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
DUMP = Path("/home/ubuntu/data/phase7_actual/activation_dump_l10")
WEIGHTS = Path("/home/ubuntu/data/phase5_bf16_layer10")
OUTDATA = Path("/home/ubuntu/data/phase7_actual")
OUT = ROOT / "results/phase7/actual_residuals"
LAYER = 10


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
    h = torch.nn.functional.silu(x @ gu[:512].T) * (x @ gu[512:].T)
    return h @ d.T


def quantize_direct(w, bits):
    """Per-output-row direct quantization. w [experts,rows,columns]."""
    if bits == 1:
        scale = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-20)
        return torch.where(w >= 0, scale, -scale)
    qmax = (1 << (bits - 1)) - 1
    scale = (w.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-20)
    return torch.round(w / scale).clamp(-qmax, qmax) * scale


def physical(bits):
    params_per_expert = 3 * 512 * 2048
    rows_per_expert = 1024 + 2048
    scale_bits = 32 * rows_per_expert
    payload_bits = bits * params_per_expert
    total_bits_per_expert = payload_bits + scale_bits
    return {
        "bpw": total_bits_per_expert / params_per_expert,
        "physical_bytes": total_bits_per_expert * 256 / 8,
        "payload_bpw": bits,
        "scale_overhead_bpw": scale_bits / params_per_expert,
    }


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    xnp = np.array(np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))
    ids = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)
    npos = xnp.shape[0]
    xall = torch.tensor(xnp, device=dev)
    idsall = torch.tensor(ids, device=dev, dtype=torch.long)

    # The controlled-runtime router is F32 and was already verified to reproduce captured ids exactly.
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    router_np = None
    for t in reader.tensors:
        if t.name == f"blk.{LAYER}.ffn_gate_inp.weight":
            router_np = np.array(t.data, dtype=np.float32)
            break
    router = torch.tensor(router_np, device=dev)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits); sm /= sm.sum(dim=1, keepdim=True)
    probs = torch.gather(sm, 1, idsall)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-30)

    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).float().to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).float().to(dev)

    yref = torch.zeros((npos, 2048), device=dev)
    assignments = []
    for e in range(256):
        mask = idsall == e
        rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
        if len(rows):
            coef = (probs.float() * mask.float()).sum(dim=1)[rows]
            yr = expert_out(xall[rows], gateup[e], down[e])
            yref.index_add_(0, rows, coef.reshape(-1, 1) * yr)
            assignments.append((e, rows, coef))
    ref_np = yref.cpu().numpy()

    methods = {}
    for bits in (1, 2, 4):
        qgu = quantize_direct(gateup, bits)
        qd = quantize_direct(down, bits)
        yq = torch.zeros_like(yref)
        for e, rows, coef in assignments:
            y = expert_out(xall[rows], qgu[e], qd[e])
            yq.index_add_(0, rows, coef.reshape(-1, 1) * y)
        residual = (yq - yref).cpu().numpy().astype(np.float32)
        name = f"direct_symmetric_int{bits}_l10.f32"
        path = OUTDATA / name
        residual.tofile(path)
        rn = np.linalg.norm(residual, axis=1)
        bn = np.linalg.norm(ref_np, axis=1)
        rel = rn / np.maximum(bn, 1e-20)
        methods[f"direct_symmetric_int{bits}"] = {
            **physical(bits),
            "file": str(path),
            "sha256": sha256_file(path),
            "mean_relative_l2": float(rel.mean()),
            "p90_relative_l2": float(np.quantile(rel, 0.9)),
            "max_relative_l2": float(rel.max()),
            "quantization": "per-output-row direct symmetric integer; 1-bit is sign with mean-absolute scale; scales fp32",
        }
        del qgu, qd, yq, residual
        torch.cuda.empty_cache()

    manifest = {
        "layer": LAYER,
        "positions": int(npos),
        "reference_identity": "same BF16 reference mixture and runtime routing as RESIDUAL_MANIFEST.json",
        "storage_evidence": "ANALYTICAL exact packed-bit accounting for payload plus fp32 row scales; downstream residuals MEASURED on controlled surrogate activations",
        "methods": methods,
        "gpu_wall_s": time.perf_counter() - t0,
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    }
    (OUT / "DIRECT_RATE_RESIDUAL_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"methods": {k: {"bpw": v["bpw"], "mean_rel": v["mean_relative_l2"]} for k, v in methods.items()}, "gpu_wall_s": manifest["gpu_wall_s"]}))


if __name__ == "__main__":
    main()
