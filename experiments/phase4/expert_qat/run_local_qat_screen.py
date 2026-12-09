#!/usr/bin/env python3
"""Bounded local expert QAT feasibility screen.

The input vectors are synthesized from measured aggregate imatrix first/second
moments.  They are not per-token activations, so SwiGLU output results are
SURROGATE evidence, never end-to-end validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402
from qat_core import (  # noqa: E402
    affine_dequant_np,
    affine_ptq_params_np,
    json_bytes,
    lloyd_max_gaussian_levels,
    make_quant_module,
    nonuniform_dequant_np,
    nonuniform_ptq_np,
    pack_affine_matrix,
    pack_nonuniform_matrix,
    packed_size_bytes,
    swiglu_expert_forward,
    unpack_affine_matrix,
    unpack_nonuniform_matrix,
)

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
IMATRIX_SHA256 = "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694"
SEED = 20261209


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_imatrix(path: Path) -> dict[int, dict[str, np.ndarray]]:
    if not path.exists():
        raise FileNotFoundError(path)
    digest = sha256_file(path)
    if digest != IMATRIX_SHA256:
        raise ValueError(f"imatrix sha256 mismatch: {digest}")
    reader = GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    layers = {}
    for layer in range(40):
        layers[layer] = {
            "counts": np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.counts"].data, dtype=np.float64)[:, 0],
            "hidden_sum": np.asarray(tensors[f"blk.{layer}.ffn_gate_exps.weight.in_sum"].data, dtype=np.float64),
            "hidden_sum2": np.asarray(tensors[f"blk.{layer}.ffn_gate_exps.weight.in_sum2"].data, dtype=np.float64),
            "down_sum": np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.in_sum"].data, dtype=np.float64),
            "down_sum2": np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.in_sum2"].data, dtype=np.float64),
        }
    return layers


def tensor_name(layer: int, kind: str) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts.{kind}"


def fetch_expert(ck: HfStreamingCheckpoint, layer: int, expert: int) -> tuple[np.ndarray, np.ndarray]:
    gu_name = tensor_name(layer, "gate_up_proj")
    down_name = tensor_name(layer, "down_proj")
    gu_b = ck.cached_first_dim(gu_name, expert, 1, namespace="phase4_expert_slices")
    down_b = ck.cached_first_dim(down_name, expert, 1, namespace="phase4_expert_slices")
    gu = tensor_bytes_to_float32(gu_b, "BF16").reshape(1, 1024, 2048)[0].copy()
    down = tensor_bytes_to_float32(down_b, "BF16").reshape(1, 2048, 512)[0].copy()
    return gu, down


def select_experts(imatrix: dict[int, dict[str, np.ndarray]], layers: list[int], mode: str) -> list[tuple[int, int, str]]:
    selected = []
    for layer in layers:
        counts = imatrix[layer]["counts"]
        order = np.argsort(counts)
        hot = int(np.argmax(counts))
        median = int(order[len(order) // 2])
        selected.append((layer, hot, "max_count"))
        if mode == "hot_median":
            selected.append((layer, median, "median_count"))
    return selected


def input_moments(stats: dict[str, np.ndarray], expert: int) -> tuple[np.ndarray, np.ndarray]:
    count = max(float(stats["counts"][expert]), 1.0)
    mean = stats["hidden_sum"][expert] / count
    second = stats["hidden_sum2"][expert] / count
    var = np.maximum(second - mean * mean, 1e-8)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def synthesize_inputs(stats: dict[str, np.ndarray], expert: int, rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = input_moments(stats, expert)
    rng = np.random.default_rng(seed)
    x = rng.normal(mean, std, size=(rows, len(mean))).astype(np.float32)
    perm = rng.permutation(rows)
    x = x[perm]
    half = rows // 2
    return torch.tensor(x[:half]), torch.tensor(x[half:])


def synthesize_training_inputs(stats: dict[str, np.ndarray], expert: int, rows: int, seed: int) -> torch.Tensor:
    mean, std = input_moments(stats, expert)
    rng = np.random.default_rng(seed)
    x = rng.normal(mean, std, size=(rows, len(mean))).astype(np.float32)
    return torch.tensor(x)


def row_hashes(x: torch.Tensor) -> set[str]:
    arr = np.ascontiguousarray(x.numpy())
    return {hashlib.sha256(arr[i].tobytes()).hexdigest() for i in range(arr.shape[0])}


def eval_output(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        y = swiglu_expert_forward(x, gu, down)
        mse = float(torch.mean((y - target) ** 2) / torch.mean(target ** 2).clamp_min(1e-20))
        return {
            "relative_squared_error": mse,
            "relative_rms_error": float(np.sqrt(max(mse, 0.0))),
            "output_mean_squared_teacher": float(torch.mean(target ** 2)),
        }


def ptq_weights(gu_np: np.ndarray, down_np: np.ndarray, kind: str, bits: int, group: int) -> tuple[torch.Tensor, torch.Tensor, int, bool]:
    roundtrip_ok = True
    total_bytes = 0
    outs = []
    for w in (gu_np, down_np):
        if kind == "affine":
            q, mn, scale = affine_ptq_params_np(w, bits, group)
            packed = pack_affine_matrix(q, mn, scale, bits, group)
            uq, umn, uscale, ubits, ugroup, _shape = unpack_affine_matrix(packed.payload)
            mn16 = mn.astype(np.float16).astype(np.float32)
            scale16 = scale.astype(np.float16).astype(np.float32)
            roundtrip_ok = roundtrip_ok and np.array_equal(uq, q) and np.array_equal(umn, mn16) and np.array_equal(uscale, scale16) and ubits == bits and ugroup == group
            rec = affine_dequant_np(uq, umn, uscale, group)
        else:
            levels = lloyd_max_gaussian_levels(bits)
            q, scale = nonuniform_ptq_np(w, levels, bits, group)
            packed = pack_nonuniform_matrix(q, levels, scale, bits, group)
            uq, ulevels, uscale, ubits, ugroup, _shape = unpack_nonuniform_matrix(packed.payload)
            levels16 = levels.astype(np.float16).astype(np.float32)
            scale16 = scale.astype(np.float16).astype(np.float32)
            roundtrip_ok = roundtrip_ok and np.array_equal(uq, q) and np.array_equal(ulevels, levels16) and np.array_equal(uscale, scale16) and ubits == bits and ugroup == group
            rec = nonuniform_dequant_np(uq, ulevels, uscale, group)
        total_bytes += packed.total_bytes
        outs.append(torch.tensor(rec, dtype=torch.float32))
    return outs[0], outs[1], total_bytes, roundtrip_ok


def train_qat_expert(
    gu_np: np.ndarray,
    down_np: np.ndarray,
    xcal: torch.Tensor,
    xval: torch.Tensor,
    xtrain: torch.Tensor,
    kind: str,
    bits: int,
    group: int,
    steps: int,
    batch: int,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    gu_teacher = torch.tensor(gu_np, dtype=torch.float32)
    down_teacher = torch.tensor(down_np, dtype=torch.float32)
    with torch.no_grad():
        ycal = swiglu_expert_forward(xcal, gu_teacher, down_teacher)
        yval = swiglu_expert_forward(xval, gu_teacher, down_teacher)
        ytrain = swiglu_expert_forward(xtrain, gu_teacher, down_teacher)

    gu_q = make_quant_module(kind, gu_teacher, bits, group, train_weight=True, train_params=True)
    down_q = make_quant_module(kind, down_teacher, bits, group, train_weight=True, train_params=True)

    def current_output(x):
        return swiglu_expert_forward(x, gu_q(), down_q())

    gu_ptq, down_ptq, _ptq_bytes, _ptq_roundtrip = ptq_weights(gu_np, down_np, kind, bits, group)
    with torch.no_grad():
        initial_val = eval_output(xval, gu_ptq, down_ptq, yval)
        initial_train = eval_output(xcal, gu_ptq, down_ptq, ycal)

    weight_params = [gu_q.weight, down_q.weight]
    quant_params = [p for name, p in list(gu_q.named_parameters()) + list(down_q.named_parameters()) if name != "weight"]
    opt = torch.optim.AdamW([
        {"params": weight_params, "lr": 3e-4, "weight_decay": 1e-6},
        {"params": quant_params, "lr": 1e-2, "weight_decay": 0.0},
    ])
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    losses = []
    order = rng.permutation(len(xtrain))
    for step in range(steps):
        pos = order[step * batch:(step + 1) * batch]
        if len(pos) < batch:
            raise ValueError("not enough fresh training rows")
        idx = torch.tensor(pos, dtype=torch.long)
        xb = xtrain[idx]
        yb = ytrain[idx]
        pred = current_output(xb)
        loss = torch.mean((pred - yb) ** 2) / torch.mean(yb ** 2).clamp_min(1e-20)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 16 == 0 or step == steps - 1:
            losses.append(float(loss.detach()))
    train_s = time.perf_counter() - t0

    total_bytes = 0
    roundtrip_ok = True
    serialized_weights = []
    for module, shape in ((gu_q, gu_np.shape), (down_q, down_np.shape)):
        if kind == "affine":
            q, mn, scale = module.hard_state()
            packed = pack_affine_matrix(q, mn, scale, bits, group)
            uq, umn, uscale, _ub, _ug, _shape = unpack_affine_matrix(packed.payload)
            mn16 = mn.astype(np.float16).astype(np.float32)
            scale16 = scale.astype(np.float16).astype(np.float32)
            roundtrip_ok = roundtrip_ok and np.array_equal(uq, q) and np.array_equal(umn, mn16) and np.array_equal(uscale, scale16)
            serialized_weights.append(torch.tensor(affine_dequant_np(uq, umn, uscale, group), dtype=torch.float32))
        else:
            q, levels, scale = module.hard_state()
            packed = pack_nonuniform_matrix(q, levels, scale, bits, group)
            uq, ulevels, uscale, _ub, _ug, _shape = unpack_nonuniform_matrix(packed.payload)
            levels16 = levels.astype(np.float16).astype(np.float32)
            scale16 = scale.astype(np.float16).astype(np.float32)
            roundtrip_ok = roundtrip_ok and np.array_equal(uq, q) and np.array_equal(ulevels, levels16) and np.array_equal(uscale, scale16)
            serialized_weights.append(torch.tensor(nonuniform_dequant_np(uq, ulevels, uscale, group), dtype=torch.float32))
        total_bytes += packed.total_bytes
        expected = packed_size_bytes(kind, shape, bits, group)
        if packed.total_bytes != expected:
            raise AssertionError((packed.total_bytes, expected))

    gu_hard, down_hard = serialized_weights
    final_val = eval_output(xval, gu_hard, down_hard, yval)
    final_train = eval_output(xcal, gu_hard, down_hard, ycal)

    return {
        "ptq_validation": initial_val,
        "ptq_calibration": initial_train,
        "qat_validation": final_val,
        "qat_calibration": final_train,
        "validation_improvement_ratio": initial_val["relative_squared_error"] / max(final_val["relative_squared_error"], 1e-30),
        "validation_error_reduction_pct": 100.0 * (1.0 - final_val["relative_squared_error"] / max(initial_val["relative_squared_error"], 1e-30)),
        "train_wall_time_s": train_s,
        "loss_tail": losses[-4:],
        "physical_bytes_two_matrices": total_bytes,
        "roundtrip_exact": roundtrip_ok,
    }


def benchmark_decode(gu_np: np.ndarray, down_np: np.ndarray, bits: int, group: int, repetitions: int = 100) -> dict[str, float]:
    # CPU torch measurement on one-token rows. This is a research upper-bound for the
    # Python/PyTorch prototype, not a production C/GGUF kernel benchmark.
    x = torch.randn(1, gu_np.shape[1], dtype=torch.float32)
    gu = torch.tensor(gu_np, dtype=torch.float32)
    down = torch.tensor(down_np, dtype=torch.float32)
    for _ in range(5):
        swiglu_expert_forward(x, gu, down)
    t0 = time.perf_counter()
    for _ in range(repetitions):
        swiglu_expert_forward(x, gu, down)
    dense_s = (time.perf_counter() - t0) / repetitions

    q, mn, scale = affine_ptq_params_np(gu_np, bits, group)
    packed = pack_affine_matrix(q, mn, scale, bits, group)
    def decode_once():
        uq, umn, uscale, _b, _g, _shape = unpack_affine_matrix(packed.payload)
        rec = torch.tensor(affine_dequant_np(uq, umn, uscale, group), dtype=torch.float32)
        return swiglu_expert_forward(x, rec, down)
    decode_once()
    t0 = time.perf_counter()
    for _ in range(repetitions):
        decode_once()
    proto_s = (time.perf_counter() - t0) / repetitions
    return {
        "dense_reference_ms_per_token": dense_s * 1000,
        "python_packed_affine_decode_ms_per_token": proto_s * 1000,
        "python_decode_overhead_ratio": proto_s / max(dense_s, 1e-12),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", default="/home/ubuntu/data/imatrix_unsloth.gguf_file")
    ap.add_argument("--cache", default="data/phase4_hf_cache")
    ap.add_argument("--out", default="results/phase4/expert_qat")
    ap.add_argument("--layers", default="0,10,20,39")
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--mode", choices=["hot", "hot_median"], default="hot")
    args = ap.parse_args()

    torch.set_num_threads(8)
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]
    imatrix = load_imatrix(Path(args.imatrix))
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=ROOT / args.cache, timeout=60)
    selected = select_experts(imatrix, layers, args.mode)

    ptq_grid = [(kind, bits, group) for kind in ("affine", "nonuniform") for bits in (2, 3, 4) for group in (64, 128, 256)]
    qat_grid = [
        ("affine", 2, 128),
        ("affine", 3, 64),
        ("affine", 3, 128),
        ("affine", 3, 256),
        ("affine", 4, 128),
        ("nonuniform", 2, 128),
        ("nonuniform", 3, 128),
        ("nonuniform", 4, 128),
    ]

    ptq_rows = []
    qat_rows = []
    manifest = {
        "seed": SEED,
        "repo": REPO,
        "revision": REVISION,
        "imatrix_sha256": IMATRIX_SHA256,
        "layers": layers,
        "samples_total_per_expert": args.samples,
        "calibration_rows": args.samples // 2,
        "validation_rows": args.samples // 2,
        "qat_steps": args.steps,
        "qat_batch": args.batch,
        "fresh_training_rows": args.steps * args.batch,
        "evidence_note": "inputs are Gaussian samples matched only to aggregate imatrix first/second moments; SwiGLU outcomes are SURROGATE, not end-to-end validation",
    }

    for layer, expert, reason in selected:
        t0 = time.time()
        gu_np, down_np = fetch_expert(ck, layer, expert)
        xcal, xval = synthesize_inputs(imatrix[layer], expert, args.samples, SEED + layer * 1000 + expert)
        xcal_np = xcal.numpy().copy()
        xval_np = xval.numpy().copy()
        xtrain = synthesize_training_inputs(imatrix[layer], expert, args.steps * args.batch, SEED + layer * 2000 + expert + 991)
        xtrain_np = xtrain.numpy().copy()
        exact_row_overlap = int(np.sum(np.all(xcal_np[:, None, :] == xval_np[None, :, :], axis=2)))
        validation_hashes = row_hashes(xval)
        training_validation_overlap = len(row_hashes(xtrain) & validation_hashes)
        calibration_validation_overlap = len(row_hashes(xcal) & validation_hashes)
        split_audit = {
            "calibration_sha256": hashlib.sha256(xcal_np.tobytes()).hexdigest(),
            "validation_sha256": hashlib.sha256(xval_np.tobytes()).hexdigest(),
            "training_sha256": hashlib.sha256(xtrain_np.tobytes()).hexdigest(),
            "training_rows": int(xtrain.shape[0]),
            "exact_row_overlap": exact_row_overlap,
            "calibration_validation_row_overlap": calibration_validation_overlap,
            "training_validation_row_overlap": training_validation_overlap,
            "validation_used_for_training": False,
            "fresh_independent_training_rows": True,
            "independence_limitation": "all splits are iid samples from the same diagonal aggregate-moment surrogate, not independent real activation traces",
        }
        (outdir / f"split_audit_l{layer}_e{expert}.json").write_text(json.dumps(split_audit, indent=2) + "\n")
        gu_t = torch.tensor(gu_np, dtype=torch.float32)
        down_t = torch.tensor(down_np, dtype=torch.float32)
        with torch.no_grad():
            yval = swiglu_expert_forward(xval, gu_t, down_t)

        for kind, bits, group in ptq_grid:
            gu_rec, down_rec, total_bytes, rt = ptq_weights(gu_np, down_np, kind, bits, group)
            ev = eval_output(xval, gu_rec, down_rec, yval)
            params = gu_np.size + down_np.size
            ptq_rows.append({
                "layer": layer,
                "expert": expert,
                "selection": reason,
                "kind": kind,
                "bits": bits,
                "group": group,
                "physical_bytes_two_matrices": total_bytes,
                "effective_bits_per_param": total_bytes * 8 / params,
                "roundtrip_exact": rt,
                **{f"validation_{k}": v for k, v in ev.items()},
                "evidence_type": "SURROGATE_MEASURED_LOCAL",
            })

        for kind, bits, group in qat_grid:
            rec = train_qat_expert(gu_np, down_np, xcal, xval, xtrain, kind, bits, group, args.steps, args.batch, SEED + layer * 977 + expert + bits * 17 + group)
            params = gu_np.size + down_np.size
            qat_rows.append({
                "layer": layer,
                "expert": expert,
                "selection": reason,
                "kind": kind,
                "bits": bits,
                "group": group,
                "effective_bits_per_param": rec["physical_bytes_two_matrices"] * 8 / params,
                **rec,
                "evidence_type": "SURROGATE_MEASURED_LOCAL",
            })

        bench = benchmark_decode(gu_np, down_np, 3, 128)
        (outdir / f"decode_benchmark_l{layer}_e{expert}.json").write_text(json.dumps({
            "layer": layer,
            "expert": expert,
            **bench,
            "evidence_type": "MEASURED_PYTHON_PROTOTYPE_SURROGATE_FOR_RUNTIME",
        }, indent=2) + "\n")
        print(json.dumps({"done": [layer, expert], "elapsed_s": time.time() - t0}), flush=True)

    def write_csv(name, rows):
        path = outdir / name
        flat = []
        for row in rows:
            r = {}
            for k, v in row.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        r[f"{k}.{kk}"] = vv
                elif isinstance(v, list):
                    r[k] = json.dumps(v)
                else:
                    r[k] = v
            flat.append(r)
        fields = sorted({k for row in flat for k in row})
        with path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            wr.writeheader()
            wr.writerows(flat)

    write_csv("LOCAL_PTQ_SCREEN.csv", ptq_rows)
    write_csv("LOCAL_QAT_SCREEN.csv", qat_rows)
    manifest["selected_experts"] = [{"layer": x[0], "expert": x[1], "selection": x[2]} for x in selected]
    manifest["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    manifest["qat_rows"] = len(qat_rows)
    manifest["ptq_rows"] = len(ptq_rows)
    (outdir / "local_qat_manifest.json").write_bytes(json_bytes(manifest))
    print(json.dumps({"ptq_rows": len(ptq_rows), "qat_rows": len(qat_rows), "out": str(outdir)}, indent=2))


if __name__ == "__main__":
    main()
