#!/usr/bin/env python3
"""Phase 2B layer-level functional compression screening.

Uses real captured expert-input activations, real router ids, and router weights
recovered from the quantized GGUF router matrices.  The reference is the current
IQ3_XXS dequantized runtime, not the original BF16 checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
DUMP = Path("/home/ubuntu/data/qwen4_activation_dump")
WIDTHS = [448, 384, 256, 192, 128, 64]
SALIENCY = ["weight_magnitude", "activation_magnitude", "routing_weighted_activation", "output_contribution", "random"]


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


def load_x(layer: int) -> np.ndarray:
    path = DUMP / f"blk_{layer}_ffn_gate_exps_weight.bin"
    raw = np.memmap(path, dtype=np.float32, mode="r")
    return np.array(raw.reshape(-1, 2048))


def router_probs(x: np.ndarray, router: np.ndarray, ids: np.ndarray) -> np.ndarray:
    z = x @ router.T
    z = z - z.max(axis=1, keepdims=True)
    sm = np.exp(z)
    sm /= sm.sum(axis=1, keepdims=True)
    selected = np.take_along_axis(sm, ids, axis=1)
    selected /= selected.sum(axis=1, keepdims=True)
    return selected.astype(np.float32)


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sqrt(np.sum((a - b) ** 2, axis=1))
    den = np.sqrt(np.sum(b ** 2, axis=1)) + 1e-20
    return float(np.mean(num / den))


def fit_weighted_ridge(h: np.ndarray, target: np.ndarray, weights: np.ndarray, prior: np.ndarray | None = None, ridge_rel: float = 1e-1) -> np.ndarray:
    """Fit D.T in H @ D.T ~= target with optional penalty toward prior D."""
    w2 = (weights.astype(np.float64) ** 2)[:, None]
    hw = h.astype(np.float64) * np.sqrt(w2)
    tw = target.astype(np.float64) * np.sqrt(w2)
    a = hw.T @ hw
    scale = float(np.trace(a) / max(1, a.shape[0]))
    lam = max(scale * ridge_rel, 1e-10)
    a += np.eye(a.shape[0], dtype=np.float64) * lam
    b = hw.T @ tw
    if prior is not None:
        b = b + lam * prior.astype(np.float64).T
    dt = np.linalg.solve(a, b)
    return dt.T.astype(np.float32)  # [out, width]


def tensor_map(reader: GGUFReader) -> dict[str, object]:
    return {t.name: t for t in reader.tensors}


def analyze_layer(reader: GGUFReader, layer: int, split: int, seed: int, joint_passes: int, max_tokens: int, dump_dir: str) -> dict:
    t0 = time.time()
    tm = tensor_map(reader)
    pre = f"blk.{layer}."
    dump = Path(dump_dir)
    x = np.array(np.memmap(dump / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))[:max_tokens]
    ids = load_ids(dump / f"blk_{layer}_ffn_gate_exps_weight_ids")[:max_tokens]
    router = np.array(tm[pre + "ffn_gate_inp.weight"].data)
    probs = router_probs(x, router, ids)
    n = x.shape[0]
    assert ids.shape[0] == n

    gate_t = tm[pre + "ffn_gate_exps.weight"]
    up_t = tm[pre + "ffn_up_exps.weight"]
    down_t = tm[pre + "ffn_down_exps.weight"]
    unique = sorted(int(v) for v in np.unique(ids))

    data = {}
    yref = np.zeros((n, 2048), dtype=np.float32)
    routed_slots = []
    for e in unique:
        rows, slots = np.where(ids == e)
        order = np.argsort(rows)
        rows = rows[order]
        slots = slots[order]
        p = probs[rows, slots].astype(np.float32)
        xs = x[rows]
        gate = dequantize(np.array(gate_t.data[e]), gate_t.tensor_type).astype(np.float32)
        up = dequantize(np.array(up_t.data[e]), up_t.tensor_type).astype(np.float32)
        down = dequantize(np.array(down_t.data[e]), down_t.tensor_type).astype(np.float32)
        g = xs @ gate.T
        u = xs @ up.T
        h = (g / (1.0 + np.exp(-g))) * u
        y = h @ down.T
        for r, pp, yy in zip(rows, p, y):
            yref[r] += pp * yy
        fit0 = rows < split
        pf = p[fit0].astype(np.float64)[:, None]
        hw = h[fit0].astype(np.float64) * pf
        yw = y[fit0].astype(np.float64) * pf
        data[e] = {
            "rows": rows, "slots": slots, "p": p, "h": h.astype(np.float32), "y": y.astype(np.float32),
            "down": down,
            "aw": hw.T @ hw,
            "bw": hw.T @ yw,
            "norms": {
                "gate": np.sqrt(np.sum(gate * gate, axis=1)),
                "up": np.sqrt(np.sum(up * up, axis=1)),
                "down": np.sqrt(np.sum(down * down, axis=0)),
            },
        }
        routed_slots.append((rows, e, p))

    rng = np.random.default_rng(seed + layer)
    train_rows = np.arange(n) < split
    eval_rows = ~train_rows

    def choose(sel_method: str, e: int, width: int) -> np.ndarray:
        d = data[e]
        tr = d["rows"] < split
        h = d["h"][tr]
        p = d["p"][tr]
        if len(h) == 0:
            h = d["h"]
            p = d["p"]
        if sel_method == "random":
            return np.sort(rng.choice(512, size=width, replace=False).astype(np.int32))
        if sel_method == "weight_magnitude":
            s = d["norms"]["gate"] ** 2 + d["norms"]["up"] ** 2 + d["norms"]["down"] ** 2
        elif sel_method == "activation_magnitude":
            s = np.mean(h * h, axis=0)
        elif sel_method == "routing_weighted_activation":
            s = np.mean((p[:, None] * h) ** 2, axis=0)
        elif sel_method == "output_contribution":
            s = np.mean((p[:, None] * h) ** 2, axis=0) * (d["norms"]["down"] ** 2)
        else:
            raise ValueError(sel_method)
        return np.sort(np.argsort(s)[-width:].astype(np.int32))

    def fit_cached(e: int, sel: np.ndarray, ridge_rel: float = 1e-1) -> np.ndarray:
        d = data[e]
        a = d["aw"][np.ix_(sel, sel)].copy()
        b = d["bw"][sel, :]
        scale = float(np.trace(a) / max(1, a.shape[0]))
        lam = max(scale * ridge_rel, 1e-10)
        a += np.eye(a.shape[0], dtype=np.float64) * lam
        b = b + lam * d["down"][:, sel].astype(np.float64).T
        return np.linalg.solve(a, b).T.astype(np.float32)

    def eval_predictions(params: dict[int, np.ndarray], selections: dict[int, np.ndarray], rows_mask: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        pred = np.zeros((n, 2048), dtype=np.float32)
        contrib = {}
        for e, d in data.items():
            sel = selections[e]
            de = params[e]
            yh = d["h"][:, sel] @ de.T
            contrib[e] = (d["p"][:, None] * yh).astype(np.float32)
            for k, r in enumerate(d["rows"]):
                pred[r] += contrib[e][k]
        return pred, contrib

    width_results = []
    # Focus detailed joint compensation on output_contribution; other saliency methods use independent refit.
    for width in WIDTHS:
        for method in SALIENCY:
            selections = {e: choose(method, e, width) for e in unique}
            direct_params = {}
            refit_params = {}
            for e, d in data.items():
                sel = selections[e]
                direct_params[e] = d["down"][:, sel].copy()
                tr = d["rows"] < split
                if np.any(tr):
                    refit_params[e] = fit_cached(e, sel)
                else:
                    refit_params[e] = d["down"][:, sel].copy()

            pred_direct, _ = eval_predictions(direct_params, selections, eval_rows)
            pred_refit, contrib_refit = eval_predictions(refit_params, selections, eval_rows)
            err_direct = rel_err(pred_direct[eval_rows], yref[eval_rows])
            err_refit = rel_err(pred_refit[eval_rows], yref[eval_rows])
            row = {
                "width": width,
                "width_fraction": width / 512,
                "saliency": method,
                "direct_joint_rel_err": err_direct,
                "independent_refit_joint_rel_err": err_refit,
                "approx_expert_parameter_fraction": width / 512,
            }

            if method == "output_contribution" and width == 256:
                # Joint coordinate descent on train rows only.  This directly minimizes
                # sum_x ||sum_i p_i(x) e_i(x)||^2 with ridge regularization.
                joint_params = {e: v.copy() for e, v in refit_params.items()}
                pcal = np.zeros((split, 2048), dtype=np.float32)
                train_contrib = {}
                yref_train = yref[:split].copy()
                for e, d in data.items():
                    tridx = np.where(d["rows"] < split)[0]
                    rows = d["rows"][tridx]
                    sel = selections[e]
                    yh = d["h"][tridx][:, sel] @ joint_params[e].T
                    con = d["p"][tridx, None] * yh
                    train_contrib[e] = (tridx, rows, con)
                    for k, r in enumerate(rows):
                        pcal[r] += con[k]

                ordered = sorted(unique, key=lambda ee: -len(data[ee]["rows"]))
                for _pass in range(joint_passes):
                    for e in ordered:
                        d = data[e]
                        tridx, rows, oldcon = train_contrib[e]
                        if len(tridx) == 0:
                            continue
                        resid_target = yref_train - (pcal - 0.0)
                        # subtract all current contributions except e by starting from reference minus P and adding e contribution
                        base = yref_train - pcal
                        target = base[rows] + oldcon
                        sel = selections[e]
                        newd = fit_weighted_ridge(d["h"][tridx][:, sel], target, d["p"][tridx], prior=d["down"][:, sel])
                        yh = d["h"][tridx][:, sel] @ newd.T
                        newcon = d["p"][tridx, None] * yh
                        delta = newcon - oldcon
                        for k, r in enumerate(rows):
                            pcal[r] += delta[k]
                        train_contrib[e] = (tridx, rows, newcon.astype(np.float32))
                        joint_params[e] = newd
                    # resid_target retained only for clarity in debugging; loss is implicit in target construction above
                    del resid_target

                pred_joint, _ = eval_predictions(joint_params, selections, eval_rows)
                err_joint = rel_err(pred_joint[eval_rows], yref[eval_rows])
                row["joint_coordinate_refit_rel_err"] = err_joint
                row["joint_improvement_vs_independent"] = (err_refit - err_joint) / max(err_refit, 1e-20)
            width_results.append(row)

    # Variable top-k using exact reference expert outputs and normalized router weights.
    topk = []
    for k in [1, 2, 4, 6, 8]:
        pred = np.zeros_like(yref)
        for r in range(n):
            for slot in range(k):
                e = int(ids[r, slot])
                # occurrence position is deterministic because ids row is unique; use direct lookup by matching row.
                d = data[e]
                occ = np.where(d["rows"] == r)[0]
                if len(occ):
                    p = probs[r, slot]
                    # fixed top-k is approximate and is not renormalized; also record normalized variant below.
                    pred[r] += p * d["y"][occ[0]]
        # renormalize weights among retained top-k, matching runtime behavior if n_expert_used changes.
        pred_norm = np.zeros_like(yref)
        renorm = probs[:, :k] / probs[:, :k].sum(axis=1, keepdims=True)
        for r in range(n):
            for slot in range(k):
                e = int(ids[r, slot])
                d = data[e]
                occ = np.where(d["rows"] == r)[0]
                if len(occ):
                    pred_norm[r] += renorm[r, slot] * d["y"][occ[0]]
        topk.append({
            "k": k,
            "unnormalized_joint_rel_err": rel_err(pred, yref),
            "renormalized_joint_rel_err": rel_err(pred_norm, yref),
        })

    return {
        "layer": layer,
        "tokens": n,
        "train_tokens": split,
        "eval_tokens": n - split,
        "unique_active_experts": len(unique),
        "reference": "dequantized IQ3_XXS routed experts; shared expert excluded because constant across compared variants",
        "router_weight_recovery": "softmax probabilities normalized over selected top-8, matching llama.cpp norm_w=true",
        "width_results": width_results,
        "fixed_topk_results": topk,
        "wall_time_s": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,10,39")
    ap.add_argument("--split", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--joint-passes", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--dump", default=str(DUMP))
    ap.add_argument("--out", default="results/phase2b/expert_functional_screen.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(str(CORE))
    layers = [int(x) for x in args.layers.split(",")]
    result = {
        "seed": args.seed,
        "layers": layers,
        "split": args.split,
        "joint_passes": args.joint_passes,
        "max_tokens": args.max_tokens,
        "core": str(CORE),
        "limitations": [
            "layer-level screening only; no end-to-end logits or PPL",
            "reference is dequantized IQ3_XXS runtime, not original BF16 model",
            "512 captured teacher-forced WikiText tokens per layer",
            "coordinate refit is linear compensation, not distillation or retraining",
        ],
        "results": [],
    }
    for layer in layers:
        print(f"layer {layer}", flush=True)
        split = min(args.split, args.max_tokens // 2)
        result["results"].append(analyze_layer(reader, layer, split, args.seed, args.joint_passes, args.max_tokens, args.dump))
        out.write_text(json.dumps(result, indent=2) + "\n")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
