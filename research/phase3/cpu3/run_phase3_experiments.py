#!/usr/bin/env python3
"""CPU-only Phase 3 expert pruning and mixed-precision screen.

Uses real aggregate llama.cpp imatrix activation statistics plus selectively
streamed BF16 expert tensors.  This is an activation-weighted first-order
screen, not an end-to-end quality measurement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402

try:
    from gguf import GGUFReader  # noqa: E402
except Exception as exc:  # pragma: no cover
    raise RuntimeError("install/import gguf before running this script") from exc

REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
REPO = "Qwen/Qwen4-35B-A3B"
IMATRIX_SHA256 = "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694"
PARAMS_PER_EXPERT = 1024 * 2048 + 2048 * 512
# Group-128 surrogate metadata cost. Ternary stores one fp16 scale per group;
# affine integer formats store fp16 scale + fp16 minimum per group. Container overhead excluded.
GROUP_SIZE = 128
TERNARY_SCALE_OVERHEAD = 16.0 / GROUP_SIZE
AFFINE_SCALE_MIN_OVERHEAD = 32.0 / GROUP_SIZE
PRECISIONS = {
    "ternary_twn_g128": {"base_bits": math.log2(3), "effective_bits": math.log2(3) + TERNARY_SCALE_OVERHEAD},
    "iq2like_nonuniform_g128": {"base_bits": 2.0, "effective_bits": 2.0 + TERNARY_SCALE_OVERHEAD},
    "q3_affine_g128": {"base_bits": 3.0, "effective_bits": 3.0 + AFFINE_SCALE_MIN_OVERHEAD},
    "q4_affine_g128": {"base_bits": 4.0, "effective_bits": 4.0 + AFFINE_SCALE_MIN_OVERHEAD},
}
PRECISION_ORDER = ["ternary_twn_g128", "iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_imatrix(path: Path) -> tuple[dict[str, Any], dict[int, dict[str, np.ndarray]]]:
    if not path.exists():
        raise FileNotFoundError(f"missing imatrix {path}; download unsloth imatrix_unsloth.gguf_file first")
    digest = sha256_file(path)
    if digest != IMATRIX_SHA256:
        raise ValueError(f"unexpected imatrix sha256 {digest}; expected {IMATRIX_SHA256}")
    reader = GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    layers: dict[int, dict[str, np.ndarray]] = {}
    for layer in range(40):
        try:
            counts = np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.counts"].data, dtype=np.float64)[:, 0]
            hidden_sum2 = np.asarray(tensors[f"blk.{layer}.ffn_gate_exps.weight.in_sum2"].data, dtype=np.float64)
            hidden_sum = np.asarray(tensors[f"blk.{layer}.ffn_gate_exps.weight.in_sum"].data, dtype=np.float64)
            down_sum2 = np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.in_sum2"].data, dtype=np.float64)
            down_sum = np.asarray(tensors[f"blk.{layer}.ffn_down_exps.weight.in_sum"].data, dtype=np.float64)
        except KeyError as exc:
            raise ValueError(f"imatrix lacks expert tensors for layer {layer}: {exc}") from exc
        if counts.shape != (256,) or hidden_sum2.shape != (256, 2048) or down_sum2.shape != (256, 512):
            raise ValueError(f"unexpected imatrix shapes at layer {layer}")
        layers[layer] = {
            "counts": counts,
            "hidden_sum2": hidden_sum2,
            "hidden_sum": hidden_sum,
            "down_sum2": down_sum2,
            "down_sum": down_sum,
        }
    layer_slots = {str(layer): float(x["counts"].sum()) for layer, x in layers.items()}
    modal_slots = float(np.median(list(layer_slots.values())))
    if modal_slots <= 0:
        raise ValueError("empty imatrix counts")
    anomalies = {k: v for k, v in layer_slots.items() if v != modal_slots}
    meta = {
        "path": str(path),
        "sha256": digest,
        "tokens": int(modal_slots / 8),
        "modal_routed_slots_per_layer": int(modal_slots),
        "layer_slots": layer_slots,
        "slot_count_anomalies": anomalies,
        "scope": "public unsloth aggregate imatrix; no per-token rows, no router probabilities, no domain labels",
    }
    return meta, layers


def decode_bf16_slice(buf: memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    arr = tensor_bytes_to_float32(bytes(buf), "BF16")
    return arr.reshape(shape)


def weighted_ref_and_errors(w: np.ndarray, sum2: np.ndarray) -> dict[str, tuple[float, float]]:
    """Return reference/error energy pairs for each precision surrogate.

    Energies are sum over uses of squared weighted linear-output error under a
    diagonal activation second-moment approximation. Quantizers are transparent
    research surrogates, not bit-exact GGUF IQ/K-quants.
    """
    s32 = sum2.astype(np.float32, copy=False)
    ref = float(np.sum(np.square(w) @ s32, dtype=np.float64))
    out: dict[str, tuple[float, float]] = {}
    rows, cols = w.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"input width {cols} is not divisible by {GROUP_SIZE}")
    xb = w.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE)
    sb = s32.reshape(1, cols // GROUP_SIZE, GROUP_SIZE)
    sb_sum = np.maximum(sb[0].sum(axis=1), 1e-30)

    # Ternary weight-network surrogate, with per-group scale. Threshold and alpha use
    # activation-weighted magnitude means; this is still a heuristic, not an optimal codec.
    aw = np.abs(xb)
    wmean = (aw * sb).sum(axis=2, keepdims=True) / sb_sum[None, :, None]
    threshold = 0.7 * wmean
    mask = aw > threshold
    denom = np.maximum((mask.astype(np.float32) * sb).sum(axis=2), 1e-30)
    alpha = (aw * mask * sb).sum(axis=2) / denom
    recon = (np.sign(xb) * mask * alpha[:, :, None]).reshape(rows, cols)
    err = recon - w
    e = float(np.sum(np.square(err) @ s32, dtype=np.float64))
    out["ternary_twn_g128"] = (ref, e)

    # Two-bit nonuniform surrogate: Gaussian Lloyd-Max levels with per-group scale.
    # This is closer in spirit to modern nonuniform low-bit quantization than a
    # min/max affine grid, but it is still not bit-exact GGUF IQ2.
    q2_levels = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
    q2_thresholds = (q2_levels[:-1] + q2_levels[1:]) * 0.5
    scale = np.sqrt((xb * xb * sb).sum(axis=2) / sb_sum[None, :]) + 1e-12
    for _ in range(2):
        z = xb / scale[:, :, None]
        idx = np.searchsorted(q2_thresholds, z)
        codes = q2_levels[idx]
        scale2 = (xb * codes * sb).sum(axis=2) / np.maximum((codes * codes * sb).sum(axis=2), 1e-30)
        scale = np.where(scale2 > 0.0, scale2, scale)
    recon = (codes * scale[:, :, None]).reshape(rows, cols)
    err = recon - w
    e = float(np.sum(np.square(err) @ s32, dtype=np.float64))
    out["iq2like_nonuniform_g128"] = (ref, e)

    # Row/block affine uniform quantization. Store logical min+scale per 128 inputs.
    mn = xb.min(axis=2)
    mx = xb.max(axis=2)
    for name, bits in [("q3_affine_g128", 3), ("q4_affine_g128", 4)]:
        levels = float(2**bits - 1)
        scale = (mx - mn) / levels
        safe = np.where(scale == 0.0, 1.0, scale).astype(np.float32)
        zero_point = np.rint(-mn / safe)
        z = xb / safe[:, :, None] + zero_point[:, :, None]
        q = np.rint(z)
        np.clip(q, 0.0, levels, out=q)
        recon = ((q - zero_point[:, :, None]) * scale[:, :, None]).reshape(rows, cols)
        err = recon - w
        e = float(np.sum(np.square(err) @ s32, dtype=np.float64))
        out[name] = (ref, e)
    return out


_WORKER_STATE: dict[str, Any] = {}


def process_expert_worker(expert: int) -> dict[str, Any]:
    st = _WORKER_STATE
    gate_raw = st["gate_raw"]
    down_raw = st["down_raw"]
    hidden_s = st["hidden_s"]
    down_s = st["down_s"]
    counts = st["counts"]
    layer = st["layer"]
    slots = st["slots"]
    positions = st["positions"]
    ge0 = expert * 1024 * 2048 * 2
    de0 = expert * 2048 * 512 * 2
    gate = decode_bf16_slice(memoryview(gate_raw)[ge0:ge0 + 1024 * 2048 * 2], (1024, 2048))
    down = decode_bf16_slice(memoryview(down_raw)[de0:de0 + 2048 * 512 * 2], (2048, 512))
    hs = hidden_s[expert]
    ds = down_s[expert]
    gm = weighted_ref_and_errors(gate, hs)
    dm = weighted_ref_and_errors(down, ds)
    prec: dict[str, float] = {}
    abserr: dict[str, float] = {}
    for p in PRECISION_ORDER:
        # Weight local relative tensor errors by parameter share. This is a scalar surrogate,
        # not a claim that gate/up error propagates linearly through SwiGLU.
        rel = (2.0 * (gm[p][1] / max(gm[p][0], 1e-30)) + (dm[p][1] / max(dm[p][0], 1e-30))) / 3.0
        prec[p] = float(rel)
        abserr[p] = float(rel * dm[p][0])
    prob = hidden_s[expert] / max(hidden_s[expert].sum(), 1e-30)
    return {
        "layer": layer,
        "expert": expert,
        "count": float(counts[expert]),
        "frequency_per_token": float(counts[expert] / positions),
        "activation_slot_share": float(counts[expert] / slots),
        "hidden_sum2_total": float(hidden_s[expert].sum()),
        "down_sum2_total": float(down_s[expert].sum()),
        "down_ref_energy": float(dm[PRECISION_ORDER[-1]][0]),
        "gateup_ref_energy": float(gm[PRECISION_ORDER[-1]][0]),
        "quant_rel_sqerr": prec,
        "quant_abs_err_surrogate": abserr,
        "input_channel_entropy": float(-np.sum(prob * np.log(prob + 1e-30)) / math.log(hs.shape[0])),
    }


def stream_weight_metrics(args: argparse.Namespace, imatrix_layers: dict[int, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    out_path = Path(args.out_dir) / "expert_weight_metrics.jsonl"
    done: set[int] = set()
    rows: list[dict[str, Any]] = []
    if out_path.exists() and args.resume:
        by_key: dict[tuple[int, int], dict[str, Any]] = {}
        truncated = False
        raw_count = 0
        with out_path.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    truncated = True
                    break
                raw_count += 1
                by_key[(int(row["layer"]), int(row["expert"]))] = row
        layer_counts: dict[int, int] = {}
        for layer, _expert in by_key:
            layer_counts[layer] = layer_counts.get(layer, 0) + 1
        complete = {layer for layer, count in layer_counts.items() if count == 256}
        rows = [by_key[k] for k in sorted(by_key) if k[0] in complete]
        done = complete
        incomplete_or_duplicated = len(rows) != len(by_key) or raw_count != len(by_key)
        if truncated or incomplete_or_duplicated:
            with out_path.open("w") as f:
                for row in rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
    elif out_path.exists() and not args.resume:
        out_path.unlink()

    layer_end = args.layer_end if args.layer_end is not None else 39
    wanted_layers = list(range(args.layer_start, layer_end + 1))
    missing = [x for x in wanted_layers if x not in done]
    if not missing:
        return rows

    ckpt = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=args.cache_dir, timeout=args.timeout)
    tensors = ckpt.tensors()

    def fetch_layer(layer: int) -> tuple[bytes, bytes]:
        gate_name = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
        down_name = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
        tensors[gate_name]
        tensors[down_name]
        gate_raw = ckpt.read_tensor(gate_name, max_bytes=2 * 1024**3)
        down_raw = ckpt.read_tensor(down_name, max_bytes=1024**3)
        return gate_raw, down_raw

    prefetch = ThreadPoolExecutor(max_workers=1)
    pending = {layer: prefetch.submit(fetch_layer, layer) for layer in missing[:2]}
    for layer in missing:
        t0 = time.time()
        gate_raw, down_raw = pending.pop(layer).result()
        later = [x for x in missing if x > layer and x not in pending]
        if later:
            nxt = later[0]
            pending[nxt] = prefetch.submit(fetch_layer, nxt)
        st = imatrix_layers[layer]
        hidden_s = st["hidden_sum2"]
        down_s = st["down_sum2"]
        counts = st["counts"]
        total_down_ref_layer = 0.0
        layer_rows: list[dict[str, Any]] = []
        _WORKER_STATE.clear()
        _WORKER_STATE.update({
            "gate_raw": gate_raw,
            "down_raw": down_raw,
            "hidden_s": hidden_s,
            "down_s": down_s,
            "counts": counts,
            "layer": layer,
            "slots": float(st["counts"].sum()),
            "positions": 380928.0,
        })
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            layer_rows = pool.map(process_expert_worker, range(256), chunksize=4)
        _WORKER_STATE.clear()
        total_down_ref_layer = sum(row["down_ref_energy"] for row in layer_rows)
        for row in layer_rows:
            row["exclusion_error_proxy_layer_share"] = row["down_ref_energy"] / max(total_down_ref_layer, 1e-30)
        mode = "a" if out_path.exists() else "w"
        with out_path.open(mode) as f:
            for row in layer_rows:
                rows.append(row)
                f.write(json.dumps(row, sort_keys=True) + "\n")
        del gate_raw, down_raw
        print(json.dumps({"layer": layer, "seconds": round(time.time() - t0, 2), "rows": len(layer_rows)}), flush=True)
    prefetch.shutdown(wait=True)
    return rows


def write_importance_csv(rows: list[dict[str, Any]], out_dir: Path) -> None:
    fields = [
        "layer", "expert", "count", "frequency_per_token", "activation_slot_share",
        "router_probability_sum", "router_probability_mean", "output_influence_proxy",
        "output_influence_per_use_proxy", "exclusion_error_proxy_layer_share", "domain_specialization", "input_channel_entropy",
        "hidden_sum2_total", "down_sum2_total", "measurement_status",
    ]
    with (out_dir / "EXPERT_IMPORTANCE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["layer"], x["expert"])):
            w.writerow({
                "layer": r["layer"],
                "expert": r["expert"],
                "count": r["count"],
                "frequency_per_token": r["frequency_per_token"],
                "activation_slot_share": r["activation_slot_share"],
                "router_probability_sum": "unavailable",
                "router_probability_mean": "unavailable",
                "output_influence_proxy": r["down_ref_energy"] if r["down_ref_energy"] is not None else "unavailable_importance_only_no_weights",
                "output_influence_per_use_proxy": float(r["down_ref_energy"]) / max(float(r["count"]), 1.0) if r["down_ref_energy"] is not None else "unavailable_importance_only_no_weights",
                "exclusion_error_proxy_layer_share": r["exclusion_error_proxy_layer_share"] if r["exclusion_error_proxy_layer_share"] is not None else "unavailable_importance_only_no_weights",
                "domain_specialization": "unavailable_no_domain_labels",
                "input_channel_entropy": r["input_channel_entropy"],
                "hidden_sum2_total": r["hidden_sum2_total"],
                "down_sum2_total": r["down_sum2_total"],
                "measurement_status": "real_aggregate_activation_counts_and_second_moments; output influence is first-order surrogate, not end-to-end measurement",
            })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", default="/home/ubuntu/data/imatrix_unsloth.gguf_file")
    ap.add_argument("--cache-dir", default="/home/ubuntu/data/hf_qwen_experts_cache")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--layer-end", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--importance-only", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta, imatrix_layers = load_imatrix(Path(args.imatrix))
    (out_dir / "imatrix_provenance.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    if args.importance_only:
        rows = []
        for layer, st in imatrix_layers.items():
            tokens = st["counts"].sum() / 8.0
            for expert in range(256):
                hs = st["hidden_sum2"][expert]
                ds = st["down_sum2"][expert]
                prob = hs / max(float(hs.sum()), 1e-30)
                entropy = float(-np.sum(prob * np.log(prob + 1e-30)) / math.log(hs.shape[0]))
                rows.append({
                    "layer": layer, "expert": expert, "count": float(st["counts"][expert]),
                    "frequency_per_token": float(st["counts"][expert] / tokens),
                    "activation_slot_share": float(st["counts"][expert] / st["counts"].sum()),
                    "down_ref_energy": None, "exclusion_error_proxy_layer_share": None,
                    "input_channel_entropy": entropy, "hidden_sum2_total": float(hs.sum()), "down_sum2_total": float(ds.sum()),
                })
    else:
        rows = stream_weight_metrics(args, imatrix_layers)
    write_importance_csv(rows, out_dir)
    print(json.dumps({"rows": len(rows), "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
