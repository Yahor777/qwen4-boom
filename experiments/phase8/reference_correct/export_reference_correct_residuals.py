#!/usr/bin/env python3
"""Build reference-correct replacement deltas against captured native IQ3 mixture output."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

DUMP = Path("/home/ubuntu/data/phase7_actual/activation_dump_l10")
WEIGHTS = Path("/home/ubuntu/data/phase5_bf16_layer10")
P7 = Path("/home/ubuntu/data/phase7_actual")
DATA = Path("/home/ubuntu/data/phase8_reference")
OUT = ROOT / "results/phase8/reference_correct"
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
LAYER = 10
WIDTH = 2048


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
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


def accumulate_mixture(y, xall, idsall, probs, e, gu, d):
    mask = idsall == e
    rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
    if len(rows) == 0:
        return 0
    coef = (probs.float() * mask.float()).sum(dim=1)[rows]
    ye = expert_out(xall[rows], gu, d)
    y.index_add_(0, rows, coef.reshape(-1, 1) * ye)
    return int(mask.sum())


def load_native():
    run = DATA / "native_capture"
    bin_path = run / "native_moe_out_l10.f32"
    meta_path = Path(str(bin_path) + ".csv")
    raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, WIDTH)
    rows = []
    with meta_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(int(row["global_pos"]))
    if len(rows) != raw.shape[0]:
        raise RuntimeError("native dump/meta row mismatch")
    if len(set(rows)) != len(rows):
        raise RuntimeError("duplicate native dump positions")
    npos = max(rows) + 1
    out = np.empty((npos, WIDTH), dtype=np.float32)
    for i, pos in enumerate(rows):
        out[pos] = raw[i]
    return out, rows


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    wall0 = time.perf_counter()

    xnp_raw = np.array(np.memmap(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    ids_raw = np.concatenate([load_ids(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)
    native_np, native_order = load_native()
    npos = xnp_raw.shape[0]
    if ids_raw.shape[0] != npos or native_np.shape[0] != npos:
        raise RuntimeError(f"shape mismatch x={xnp_raw.shape} ids={ids_raw.shape} native={native_np.shape}")

    # llama evaluates four context chunks in parallel. Each 512-token graph invocation is
    # four 128-token microbatch slices, so the raw imatrix dump order is not corpus order.
    raw_to_pos = []
    for chunk in range(5):
        for row in range(512):
            if chunk < 4:
                seq = row // 128
                raw_to_pos.append(seq * 512 + chunk * 128 + (row % 128))
            else:
                raw_to_pos.append(2048 + row)
    raw_to_pos = np.array(raw_to_pos, dtype=np.int64)
    native_pred = np.array(native_order, dtype=np.int64)
    if not np.array_equal(raw_to_pos, native_pred):
        raise RuntimeError("native capture position order does not match expected parallel-microbatch order")
    xnp = np.empty_like(xnp_raw)
    ids = np.empty_like(ids_raw)
    xnp[raw_to_pos] = xnp_raw
    ids[raw_to_pos] = ids_raw

    from gguf import GGUFReader
    from gguf.quants import dequantize
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    pre = f"blk.{LAYER}."
    router = torch.tensor(np.array(tm[pre + "ffn_gate_inp.weight"].data, dtype=np.float32), device=dev)
    xall = torch.tensor(xnp, device=dev)
    idsall = torch.tensor(ids, device=dev, dtype=torch.long)
    logits = xall @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    sm = torch.exp(logits)
    sm = sm / sm.sum(dim=1, keepdim=True)
    recalc = torch.argsort(sm, dim=1, descending=True)[:, :8]
    top1_agreement = float((recalc[:, 0] == idsall[:, 0]).float().mean())
    overlaps = []
    for i in range(0, npos, 512):
        a = recalc[i:i + 512]
        b = idsall[i:i + 512]
        overlaps.append((a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2).float().mean(dim=1))
    top8_overlap = float(torch.cat(overlaps).mean())
    probs = torch.gather(sm, 1, idsall)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-30)

    gpu0 = time.perf_counter()
    gateup = load_bf16_stack("gate_up", (256, 1024, 2048)).float().to(dev)
    down = load_bf16_stack("down", (256, 2048, 512)).float().to(dev)
    ybf16 = torch.zeros((npos, WIDTH), device=dev)
    assignments = {}
    for e in range(256):
        assignments[e] = accumulate_mixture(ybf16, xall, idsall, probs, e, gateup[e], down[e])
    torch.cuda.synchronize()

    yiq3 = torch.zeros((npos, WIDTH), device=dev)
    gate_t = tm[pre + "ffn_gate_exps.weight"]
    up_t = tm[pre + "ffn_up_exps.weight"]
    down_t = tm[pre + "ffn_down_exps.weight"]
    for e in range(256):
        gate = torch.tensor(dequantize(np.array(gate_t.data[e]), gate_t.tensor_type).astype(np.float32), device=dev)
        up = torch.tensor(dequantize(np.array(up_t.data[e]), up_t.tensor_type).astype(np.float32), device=dev)
        dn = torch.tensor(dequantize(np.array(down_t.data[e]), down_t.tensor_type).astype(np.float32), device=dev)
        gu = torch.cat([gate, up], dim=0)
        accumulate_mixture(yiq3, xall, idsall, probs, e, gu, dn)
        del gate, up, dn, gu
    torch.cuda.synchronize()
    gpu_wall = time.perf_counter() - gpu0

    yref_np = ybf16.cpu().numpy().astype(np.float32)
    yiq3_np = yiq3.cpu().numpy().astype(np.float32)
    native = native_np.astype(np.float32)
    iq3_gap = yiq3_np - native
    iq3_gap_rel = np.linalg.norm(iq3_gap, axis=1) / np.maximum(np.linalg.norm(native, axis=1), 1e-20)

    stats_old = {}
    with (P7 / "qmoe_residual_token_stats_l10.csv").open() as f:
        for row in csv.DictReader(f):
            stats_old[int(row["position"])] = float(row["reference_norm"])
    ref_norm = np.linalg.norm(yref_np, axis=1)
    stats_old_pos = np.empty(npos, dtype=np.float64)
    for i in range(npos):
        stats_old_pos[raw_to_pos[i]] = stats_old[i]
    ref_norm_absdiff = np.abs(ref_norm - stats_old_pos)
    ref_norm_reldiff = ref_norm_absdiff / np.maximum(ref_norm, 1e-20)

    qmoe_old_raw = np.array(np.memmap(P7 / "qmoe_actual_residual_l10.f32", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    int4_old_raw = np.array(np.memmap(P7 / "direct_symmetric_int4_l10.f32", dtype=np.float32, mode="r").reshape(-1, WIDTH))
    qmoe_old = np.empty_like(qmoe_old_raw)
    int4_old = np.empty_like(int4_old_raw)
    qmoe_old[raw_to_pos] = qmoe_old_raw
    int4_old[raw_to_pos] = int4_old_raw
    candidates = {
        "native_iq3_replacement": native,
        "bf16_expert_replacement": yref_np,
        "actual_qmoe_replacement": yref_np + qmoe_old,
        "direct_int4_replacement": yref_np + int4_old,
    }

    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    methods = {}
    token_path = DATA / "reference_correct_token_stats_l10.csv"
    with token_path.open("w") as f:
        f.write("position,native_norm,bf16_norm,offline_iq3_norm,offline_iq3_capture_relative_l2\n")
        for i in range(npos):
            f.write(f"{i},{np.linalg.norm(native[i]):.9g},{ref_norm[i]:.9g},{np.linalg.norm(yiq3_np[i]):.9g},{iq3_gap_rel[i]:.9g}\n")

    for name, ycand in candidates.items():
        delta = (ycand - native).astype(np.float32)
        path = DATA / f"{name}_delta_l10.f32"
        delta.tofile(path)
        dn = np.linalg.norm(delta, axis=1)
        bn = np.linalg.norm(native, axis=1)
        rel = dn / np.maximum(bn, 1e-20)
        methods[name] = {
            "file": str(path),
            "sha256": sha256_file(path),
            "mean_relative_l2_to_native_iq3": float(rel.mean()),
            "p90_relative_l2_to_native_iq3": float(np.quantile(rel, 0.9)),
            "max_relative_l2_to_native_iq3": float(rel.max()),
            "mean_delta_norm": float(dn.mean()),
            "exact_zero_positions": int(np.sum(dn == 0.0)),
        }
    methods["actual_qmoe_replacement"].update({"bpw": 0.9074294368426005, "physical_bytes": 91344838, "candidate_source": "BF16 QMoE residual artifact reused additively with recomputed BF16 reference"})
    methods["direct_int4_replacement"].update({"bpw": 4.03125, "physical_bytes": 405798912, "candidate_source": "Phase7 direct symmetric int4 residual artifact reused additively with recomputed BF16 reference"})
    methods["bf16_expert_replacement"].update({"bpw": 16.0, "physical_bytes": 1610612736, "candidate_source": "original BF16 expert weights"})

    manifest = {
        "layer": LAYER,
        "positions": int(npos),
        "dtype": "float32 row-major [position,2048]",
        "shape": [int(npos), WIDTH],
        "reference_identity": "captured native controlled-runtime IQ3_XXS routed mixture output before shared-expert addition, exact positions from runtime hook",
        "activation_identity": "Phase7 captured controlled-runtime inputs blk.10.ffn_gate_exps on identical Phase6 heldout corpus positions",
        "replacement_formula": "delta = y_candidate - y_native_IQ3_captured; replay adds delta to native runtime output, yielding candidate replacement in isolated teacher-forced intervention",
        "exact_scale": "unnormalized absolute replacement delta; eps=1; no rescaling",
        "position_alignment": {
            "native_positions": int(len(native_order)),
            "native_min": int(min(native_order)),
            "native_max": int(max(native_order)),
            "unique_positions": int(len(set(native_order))),
            "router_top1_reconstruction": top1_agreement,
            "router_top8_mean_overlap": top8_overlap,
            "bf16_reference_norm_max_relative_recompute_diff_vs_phase7_stats_after_reorder": float(ref_norm_reldiff.max()),
            "bf16_reference_norm_mean_relative_recompute_diff_vs_phase7_stats_after_reorder": float(ref_norm_reldiff.mean()),
            "raw_order_correction": "Phase7 imatrix activation/residual rows were raw parallel-microbatch order; Phase8 permutes them into corpus position order before replacement",
        },
        "offline_iq3_vs_captured_native": {
            "mean_relative_l2": float(iq3_gap_rel.mean()),
            "p90_relative_l2": float(np.quantile(iq3_gap_rel, 0.9)),
            "max_relative_l2": float(iq3_gap_rel.max()),
            "note": "diagnostic only; replacement deltas use captured native runtime output directly",
        },
        "methods": methods,
        "source_hashes": {
            "activations_sha256": sha256_file(DUMP / f"blk_{LAYER}_ffn_gate_exps_weight.bin"),
            "native_capture_sha256": sha256_file(DATA / "native_capture/native_moe_out_l10.f32"),
            "phase7_qmoe_residual_sha256": sha256_file(P7 / "qmoe_actual_residual_l10.f32"),
            "phase7_direct_int4_residual_sha256": sha256_file(P7 / "direct_symmetric_int4_l10.f32"),
            "token_stats_sha256": sha256_file(token_path),
        },
        "expert_assignment_counts_nonzero": {str(e): int(c) for e, c in assignments.items() if c},
        "gpu_wall_s_streaming_expert_evaluation": gpu_wall,
        "wall_s_total_including_cpu_dequant": time.perf_counter() - wall0,
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "evidence": "MEASURED candidate outputs on captured controlled-runtime inputs; replacement replay remains isolated teacher-forced intervention/SURROGATE, not integrated codec validation",
    }
    (OUT / "RESIDUAL_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"methods": {k: v["mean_relative_l2_to_native_iq3"] for k, v in methods.items()}, "iq3_capture_gap": manifest["offline_iq3_vs_captured_native"], "gpu_wall_s": gpu_wall, "peak_mib": manifest["gpu_peak_memory_bytes"] / 1048576}))


if __name__ == "__main__":
    main()
