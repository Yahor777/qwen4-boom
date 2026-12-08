#!/usr/bin/env python3
"""Local first-step expert-mixture error diagnostic for structurally pruned routing.

Uses real captured MoE input activations and baseline top-k ids. The candidate
router is the exact conditional masked router on those same inputs. This is a
layer-local diagnostic, not an end-to-end quality metric.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
DUMP = Path("/home/ubuntu/data/qwen4_activation_dump_2048")
OUT = ROOT / "results/phase3/expert_validation/local_expert_error.json"
SEL = ROOT / "results/phase3/expert_validation/expert_selections.json"
FREQ = ROOT / "results/phase3/expert_validation/expert_selections_frequency.json"
FUSION = ROOT / "results/phase3/expert_validation/expert_selections_fusion.json"
PUBLIC = ROOT / "results/phase3/expert_validation/expert_selections_public_frequency.json"


def load_ids(base: Path) -> np.ndarray:
    lines = base.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = [int(x) for x in lines[1].split(",")]
    raw = np.fromfile(base.with_suffix(".bin"), dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            off = row * nb1 + idx * nb0
            out[row, idx] = np.frombuffer(raw[off:off + 4], dtype=np.int32)[0]
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expert_y(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    g = x @ gate.T
    u = x @ up.T
    h = (g / (1.0 + np.exp(-g))) * u
    return h @ down.T


def main() -> None:
    started = time.perf_counter()
    selections = json.loads(SEL.read_text())
    freq = json.loads(FREQ.read_text())["selections"]
    for key in ("e128", "e160"):
        selections[key + "_freq"] = freq[key]
    if FUSION.exists():
        fusion = json.loads(FUSION.read_text())["selections"]
        for key in ("e128", "e160"):
            selections[key + "_fusion"] = fusion[key + "_fusion"]
    if PUBLIC.exists():
        public = json.loads(PUBLIC.read_text())["selections"]
        for key in ("e128_publicfreq", "e160_publicfreq"):
            selections[key] = public[key]
    reader = GGUFReader(str(CORE))
    tm = {t.name: t for t in reader.tensors}
    rows_eval = np.arange(1920, 2048)
    out = {"scope": "layer-local first-step mixture error on captured English MoE inputs; not end-to-end quality", "rows_per_layer": len(rows_eval), "layers": {}}
    for layer in (10, 39):
        pre = f"blk.{layer}."
        x_all = np.array(np.memmap(DUMP / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))[rows_eval]
        ids_base = load_ids(DUMP / f"blk_{layer}_ffn_gate_exps_weight_ids")[rows_eval]
        router = np.array(tm[pre + "ffn_gate_inp.weight"].data, dtype=np.float32)
        probs = softmax(x_all @ router.T).astype(np.float32)
        base_w = np.take_along_axis(probs, ids_base, axis=1)
        base_w /= base_w.sum(axis=1, keepdims=True)
        gate_t = tm[pre + "ffn_gate_exps.weight"]
        up_t = tm[pre + "ffn_up_exps.weight"]
        down_t = tm[pre + "ffn_down_exps.weight"]
        configs = ("e160", "e128", "e160_freq", "e128_freq", "e128_fusion", "e128_publicfreq")
        routed = {}
        needed: dict[int, set[int]] = {}
        base_w = np.take_along_axis(probs, ids_base, axis=1)
        base_w /= base_w.sum(axis=1, keepdims=True)
        for e, r, sl in zip(ids_base.reshape(-1), np.repeat(np.arange(len(rows_eval)), 8), np.tile(np.arange(8), len(rows_eval))):
            needed.setdefault(int(e), set()).add(int(r))
        for cfg in configs:
            keep = np.array(sorted(selections[cfg][str(layer)]), dtype=np.int32)
            masked = np.full_like(probs, -np.inf)
            masked[:, keep] = probs[:, keep]
            ids_cand = np.argsort(-masked, axis=1)[:, :8].astype(np.int32)
            cand_w = np.take_along_axis(probs, ids_cand, axis=1)
            cand_w /= cand_w.sum(axis=1, keepdims=True)
            routed[cfg] = (ids_cand, cand_w)
            for e, r in zip(ids_cand.reshape(-1), np.repeat(np.arange(len(rows_eval)), 8)):
                needed.setdefault(int(e), set()).add(int(r))

        ycache: dict[tuple[int, int], np.ndarray] = {}
        for e in sorted(needed):
            rows = np.array(sorted(needed[e]), dtype=np.int64)
            gate = dequantize(np.array(gate_t.data[e]), gate_t.tensor_type).astype(np.float32)
            up = dequantize(np.array(up_t.data[e]), up_t.tensor_type).astype(np.float32)
            down = dequantize(np.array(down_t.data[e]), down_t.tensor_type).astype(np.float32)
            yy = expert_y(x_all[rows], gate, up, down).astype(np.float32)
            for rr, yrow in zip(rows, yy):
                ycache[(e, int(rr))] = yrow

        def mixture(ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
            ymix = np.zeros((len(rows_eval), 2048), dtype=np.float32)
            for r in range(len(rows_eval)):
                for sl in range(8):
                    ymix[r] += weights[r, sl] * ycache[(int(ids[r, sl]), r)]
            return ymix

        y_base = mixture(ids_base, base_w)
        layer_out = {}
        for cfg in configs:
            ids_cand, cand_w = routed[cfg]
            y_cand = mixture(ids_cand, cand_w)
            rel = np.sqrt(np.sum((y_cand - y_base) ** 2, axis=1)) / (np.sqrt(np.sum(y_base ** 2, axis=1)) + 1e-20)
            removed_mass_rows = []
            for i in range(len(rows_eval)):
                removed = set(map(int, ids_base[i])) - set(map(int, ids_cand[i]))
                removed_mass_rows.append(sum(float(base_w[i, j]) for j in range(8) if int(ids_base[i, j]) in removed))
            inter = np.array([len(set(map(int, ids_base[i])).intersection(set(map(int, ids_cand[i])))) for i in range(len(rows_eval))], dtype=np.float32)
            layer_out[cfg] = {
                "router_top1_agreement": float(np.mean(ids_base[:, 0] == ids_cand[:, 0])),
                "router_mean_top8_set_intersection": float(np.mean(inter)),
                "router_exact_set_top8_agreement": float(np.mean(inter == 8)),
                "mixture_rel_err_mean": float(np.mean(rel)),
                "mixture_rel_err_p95": float(np.quantile(rel, 0.95)),
                "mixture_rel_err_p99": float(np.quantile(rel, 0.99)),
                "mixture_rel_err_max": float(np.max(rel)),
                "baseline_weight_mass_replaced_mean": float(np.mean(removed_mass_rows)),
                "baseline_weight_mass_replaced_p95": float(np.quantile(removed_mass_rows, 0.95)),
                "active_expert_count": int(len(set(map(int, np.unique(ids_cand))))),
            }
        out["layers"][str(layer)] = layer_out
    out["wall_time_s"] = time.perf_counter() - started
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "wall_time_s": out["wall_time_s"], "layers": out["layers"]}))


if __name__ == "__main__":
    main()
