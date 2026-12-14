#!/usr/bin/env python3
"""CPU-only Phase 7 gauge balancing and bounded upstream trellis screen."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))

from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402
from phase6_core import exact_slot_outputs, load_layer_activation, make_slots, quantize_scalar_candidate, rel_l2_rows, routing_probs  # noqa: E402
from run_phase6_screen import load_bf16_subset, domain_map, stratified_splits  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
SEED = 20261209
OUT = ROOT / "results/phase7/gauge_trellis"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def bf16_np(a: np.ndarray) -> np.ndarray:
    return torch.tensor(a, dtype=torch.float32).to(torch.bfloat16).to(torch.float32).numpy()


def norm01(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=np.float64), 1e-12)
    return v / np.exp(np.mean(np.log(v)))


def compute_channel_stats(x: torch.Tensor, ids, probs, layer: int, selected: list[int], rows_allowed, gate, up, down):
    slots = make_slots(ids, probs, selected, rows_allowed)
    nsel, inter = len(selected), gate.shape[1]
    stats = {
        "down_rms": np.zeros((nsel, inter), np.float32), "down_max": np.zeros((nsel, inter), np.float32),
        "down_q10": np.zeros((nsel, inter), np.float32), "down_q50": np.zeros((nsel, inter), np.float32), "down_q90": np.zeros((nsel, inter), np.float32),
        "up_norm": np.zeros((nsel, inter), np.float32), "gate_norm": np.zeros((nsel, inter), np.float32),
        "gate_preact_rms": np.zeros((nsel, inter), np.float32), "gate_act_rms": np.zeros((nsel, inter), np.float32), "up_act_rms": np.zeros((nsel, inter), np.float32),
        "gate_act_q90": np.zeros((nsel, inter), np.float32), "up_act_q90": np.zeros((nsel, inter), np.float32),
        "act_rms": np.zeros((nsel, inter), np.float32), "contrib_norm": np.zeros((nsel, inter), np.float32),
        "sensitivity": np.zeros((nsel, inter), np.float32), "slots": np.zeros(nsel, np.int64),
    }
    for oe in range(nsel):
        D = down[oe].astype(np.float64)
        U = up[oe].astype(np.float64)
        G = gate[oe].astype(np.float64)
        absd = np.abs(D)
        stats["down_rms"][oe] = np.sqrt((D * D).mean(0))
        stats["down_max"][oe] = absd.max(0)
        stats["down_q10"][oe], stats["down_q50"][oe], stats["down_q90"][oe] = np.quantile(absd, [0.1, 0.5, 0.9], axis=0)
        stats["up_norm"][oe] = np.sqrt((U * U).mean(1))
        stats["gate_norm"][oe] = np.sqrt((G * G).mean(1))
        mask = slots["expert"] == oe
        rows = slots["token"][mask]
        stats["slots"][oe] = len(rows)
        if len(rows):
            xe = x[rows].double()
            g = xe @ torch.tensor(G).T
            u = xe @ torch.tensor(U).T
            sg = torch.nn.functional.silu(g)
            h = sg * u
            w = slots["prob"][mask].double()[:, None]
            hw = h * w
            stats["gate_preact_rms"][oe] = torch.sqrt((g * g).mean(0)).float().numpy()
            stats["gate_act_rms"][oe] = torch.sqrt((sg * sg).mean(0)).float().numpy()
            stats["up_act_rms"][oe] = torch.sqrt((u * u).mean(0)).float().numpy()
            stats["gate_act_q90"][oe] = torch.quantile(sg.abs().float(), 0.9, dim=0).numpy()
            stats["up_act_q90"][oe] = torch.quantile(u.abs().float(), 0.9, dim=0).numpy()
            stats["act_rms"][oe] = torch.sqrt((h * h).mean(0)).float().numpy()
            # Router-weighted output contribution norm per intermediate channel.
            contrib = (hw[:, :, None] * torch.tensor(D.T)[None, :, :]).norm(dim=2)
            stats["contrib_norm"][oe] = torch.sqrt((contrib * contrib).mean(0)).float().numpy()
            # Calibration-only sensitivity proxy: routed-weighted squared intermediate activity times down-column squared mass.
            sens = ((h * h) * w * w).mean(0) * torch.tensor((D * D).mean(0))
            stats["sensitivity"][oe] = sens.float().numpy()
    return stats, slots


def scale_vectors(stats):
    down = stats["down_rms"].astype(np.float64) + 1e-12
    up = stats["up_norm"].astype(np.float64) + 1e-12
    sens = stats["sensitivity"].astype(np.float64) + 1e-12
    b = norm01(down)
    c = norm01(np.sqrt(down / up))
    smed = np.median(sens, axis=1, keepdims=True)
    d = norm01(c * (sens / smed) ** 0.25)
    d = np.clip(d, 1e-2, 1e2)
    d = norm01(d)
    return {"identity": np.ones_like(b), "downrms": b, "joint": c, "sensitivity": d}


def apply_scale(gate, up, down, s, perm=None):
    ss = np.asarray(s, dtype=np.float32)
    g2 = np.array(gate, copy=True)
    u2 = up * ss[:, None]
    d2 = down * (1.0 / ss)[None, :]
    if perm is not None:
        p = np.asarray(perm)
        g2, u2, d2 = g2[p], u2[p], d2[:, p]
    return g2.astype(np.float32), u2.astype(np.float32), d2.astype(np.float32)


def eval_mats(x, slots_e, ref, g, u, d):
    pred = exact_slot_outputs(x, slots_e, np.asarray(g)[None], np.asarray(u)[None], np.asarray(d)[None])
    err = rel_l2_rows(pred, ref).cpu().numpy()
    return pred, err


def slots_for_one(slots, oe):
    m = slots["expert"] == oe
    return {k: v[m] if k != "expert" else torch.zeros(int(m.sum()), dtype=torch.long) for k, v in slots.items()}


def _affine_rows(W: np.ndarray, bits: int, group=256):
    rows, cols = W.shape
    blocks = W.reshape(rows, cols // group, group).astype(np.float32, copy=False)
    lo = blocks.min(axis=2)
    hi = blocks.max(axis=2)
    qmax = (1 << bits) - 1
    scale = bf16_np(np.maximum((hi - lo) / qmax, 1e-12).astype(np.float32))
    lo = bf16_np(lo.astype(np.float32))
    q = np.rint((blocks - lo[:, :, None]) / scale[:, :, None]).clip(0, qmax)
    dq = lo[:, :, None] + q * scale[:, :, None]
    return dq.reshape(rows, cols).astype(np.float32)


def row_group_quant(W: np.ndarray, bits: int, q2mask=None, group=256):
    rows, cols = W.shape
    scale_count = rows * (cols // group)
    if q2mask is None:
        out = _affine_rows(W, bits, group)
        payload_bits = rows * cols * bits
    else:
        out = np.empty_like(W, dtype=np.float32)
        q2mask = np.asarray(q2mask, dtype=bool)
        if np.any(~q2mask):
            out[~q2mask] = _affine_rows(W[~q2mask], 1, group)
        if np.any(q2mask):
            out[q2mask] = _affine_rows(W[q2mask], 2, group)
        payload_bits = int((~q2mask).sum() * cols + q2mask.sum() * cols * 2)
    width_bits = rows if q2mask is not None else 0
    bits_total = payload_bits + scale_count * 32 + width_bits
    return out, int((bits_total + 7) // 8), int(bits_total)


def mixed_q2_rows(W, frac, sens_rows):
    n = W.shape[0]
    k = int(round(n * frac))
    order = np.argsort(-sens_rows)
    mask = np.zeros(n, dtype=bool); mask[order[:k]] = True
    return mask


def quantize_scalar(gate, up, down, xcov, hcov, target):
    if target == "scalar1":
        gs, gb, _ = row_group_quant(gate, 1); us, ub, _ = row_group_quant(up, 1); ds, db, _ = row_group_quant(down, 1)
    elif target == "scalar2":
        gs, gb, _ = row_group_quant(gate, 2); us, ub, _ = row_group_quant(up, 2); ds, db, _ = row_group_quant(down, 2)
    elif target in ("scalar_mixed15", "scalar_mixed20"):
        frac = 0.375 if target.endswith("15") else 0.875
        gm = mixed_q2_rows(gate, frac, (gate * gate) @ xcov); um = mixed_q2_rows(up, frac, (up * up) @ xcov); dm = mixed_q2_rows(down, frac, (down * down) @ hcov)
        gs, gb, _ = row_group_quant(gate, 1, gm); us, ub, _ = row_group_quant(up, 1, um); ds, db, _ = row_group_quant(down, 1, dm)
    else:
        raise ValueError(target)
    return {"gate": gs, "up": us, "down": ds, "bytes": {"gate": gb, "up": ub, "down": db}}


def upstream_trellis(gate, up, down, hx, hh, k=1):
    os.environ["OPGRAPH_DEVICE"] = "cpu"
    sys.path.insert(0, os.environ.get("LOOKATMYQUANT_ROOT", "/home/ubuntu/repos/lookatmyquant"))
    from opgraph import codes as C  # noqa: PLC0415
    from opgraph.frame import core_bits  # noqa: PLC0415
    torch.set_num_threads(8)
    code = C.RowTrellisCode(12, k, T=256, width=16, look=8)
    outs = {}; proj_bits = {}
    gu_nets = C.ldlq_words([torch.tensor(gate, dtype=torch.float64), torch.tensor(up, dtype=torch.float64)], torch.tensor(hx, dtype=torch.float64), code, [0, 1], incoherent=True, out_rot=False)
    for net in gu_nets:
        net.cores["W.S"].data = net.cores["W.S"].data.to(torch.float16).to(torch.float64)
    for name, net, W in zip(("gate", "up"), gu_nets, (gate, up)):
        outs[name] = net.matrix(dtype=torch.float64).cpu().numpy().astype(np.float32)
        proj_bits[name] = net.rate_bits()
    dnet = C.ldlq_words([torch.tensor(down, dtype=torch.float64)], torch.tensor(hh, dtype=torch.float64), code, [0], incoherent=True, out_rot=False)[0]
    dnet.cores["W.S"].data = dnet.cores["W.S"].data.to(torch.float16).to(torch.float64)
    outs["down"] = dnet.matrix(dtype=torch.float64).cpu().numpy().astype(np.float32)
    proj_bits["down"] = dnet.rate_bits()
    # rate_bits prices trellis states, 16-bit row scales and explicit randomized-Hadamard signs.
    # The upstream saved representation records the transform seed instead of the expanded sign tensor,
    # so replace sign metadata with seed bits: one 64-bit seed shared by gate/up and one for down.
    physical = {}
    seed_bits = {"gate": 32, "up": 32, "down": 64}
    for name, bits in proj_bits.items():
        net = {"gate": gu_nets[0], "up": gu_nets[1], "down": dnet}[name]
        rht_bits = sum(core_bits(c) for c in net.cores.values() if c.domain.kind == "rht")
        physical[name] = int(np.ceil((bits - rht_bits + seed_bits[name]) / 8) + 32)
    physical["total"] = int(sum(physical[name] for name in ("gate", "up", "down")))
    physical["theoretical_bits"] = sum(proj_bits.values())
    return outs, physical


def summarize(err):
    if len(err) == 0:
        return {"mean": float("nan"), "p90": float("nan"), "sample_count": 0}
    e = np.asarray(err)
    return {"mean": float(e.mean()), "p90": float(np.quantile(e, 0.9)), "sample_count": int(len(e))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 10, 20, 39])
    ap.add_argument("--experts-per-layer", type=int, default=4)
    ap.add_argument("--trellis-experts", type=int, default=1)
    ap.add_argument("--trellis-layer", type=int, default=0)
    ap.add_argument("--activation-dump", type=Path, default=ROOT / "data/phase5_activation_dump_test")
    ap.add_argument("--lookatmyquant", type=Path, default=Path("/home/ubuntu/repos/lookatmyquant"))
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--domain-labels", type=Path)
    args = ap.parse_args()
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    os.environ["LOOKATMYQUANT_ROOT"] = str(args.lookatmyquant.expanduser())
    torch.manual_seed(SEED); np.random.seed(SEED)
    cache = ROOT / "data/phase5_hf_cache"
    ck = HfStreamingCheckpoint(REPO, REV, cache)
    dump = args.activation_dump
    manifest_path = dump / "capture_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.corpus is not None:
        corpus = args.corpus.expanduser()
    elif (dump / "capture_corpus.txt").exists():
        corpus = dump / "capture_corpus.txt"
    elif manifest.get("corpus_path"):
        corpus = Path(manifest["corpus_path"]).expanduser()
    else:
        corpus = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt"
    corpus_sha256 = sha(corpus.read_bytes())
    if manifest.get("corpus_sha256") and manifest["corpus_sha256"] != corpus_sha256:
        raise RuntimeError(f"corpus hash mismatch for {dump}: capture used {manifest['corpus_sha256']}, got {corpus_sha256}")
    if args.domain_labels is not None:
        domains_path = args.domain_labels.expanduser()
    elif (dump / "capture_corpus.txt.domains").exists():
        domains_path = dump / "capture_corpus.txt.domains"
    elif manifest.get("domain_labels_path"):
        domains_path = Path(manifest["domain_labels_path"]).expanduser()
    elif Path(str(corpus) + ".domains").exists():
        domains_path = Path(str(corpus) + ".domains")
    else:
        raise RuntimeError(f"no domain labels found for {corpus}; provide --domain-labels")
    labels_sha256 = sha(domains_path.read_bytes())
    if manifest.get("domain_labels_sha256") and manifest["domain_labels_sha256"] != labels_sha256:
        raise RuntimeError(f"domain label hash mismatch for {dump}: capture used {manifest['domain_labels_sha256']}, got {labels_sha256}")
    tokenizer = cache / "small/tokenizer-compat/tokenizer.json"
    x0, _ = load_layer_activation(args.activation_dump, args.layers[0])
    row_domain = domain_map(len(x0), corpus, tokenizer, domains_path)
    splits = stratified_splits(row_domain)
    all_stats = {"layer_ids": [], "expert_ids": [], "up_norms": [], "down_norms": [], "down_max": [], "down_q10": [], "down_q50": [], "down_q90": [], "gate_norms": [], "contrib_norms": [], "activation_rms": [], "gate_preact_rms": [], "gate_act_rms": [], "up_act_rms": [], "gate_act_q90": [], "up_act_q90": [], "sensitivity": [], "scale_vectors": [], "slots": []}
    rd_rows = []; tok_rows = []; corr_rows = []; residuals = []
    audit = {"layers": {}, "splits": {k: len(v) for k, v in splits.items()}, "seed": SEED, "revision": REV,
             "lookatmyquant_path": str(args.lookatmyquant.expanduser().resolve()),
             "corpus_path": str(corpus), "corpus_sha256": corpus_sha256, "domain_labels_path": str(domains_path), "domain_labels_sha256": labels_sha256, "capture_manifest": manifest,
             "tokenizer_path": str(tokenizer), "validation_use": "validation/test not used for expert selection, covariance, scale vectors, permutation, quantization allocation, or tuning"}
    from qwen4boom.hf_stream import tensor_bytes_to_float32  # noqa: PLC0415
    for layer in args.layers:
        x, ids = load_layer_activation(args.activation_dump, layer)
        router_bytes = ck.read_tensor(f"model.language_model.layers.{layer}.mlp.gate.weight")
        router = torch.tensor(tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
        probs = routing_probs(x, ids, router)
        freq = torch.bincount(ids[list(splits["calibration"])].flatten(), minlength=256)
        selected = torch.topk(freq, args.experts_per_layer).indices.tolist()
        gate, up, down, wh = load_bf16_subset(ck, layer, selected)
        stats, cal_slots = compute_channel_stats(x, ids, probs, layer, selected, splits["calibration"], gate, up, down)
        scales = scale_vectors(stats)
        val_slots = make_slots(ids, probs, selected, splits["validation"])
        test_slots = make_slots(ids, probs, selected, splits["test"])
        orig_params_per_expert = int(gate[0].size + up[0].size + down[0].size)
        for oe, ex in enumerate(selected):
            all_stats["layer_ids"].append(layer); all_stats["expert_ids"].append(ex)
            all_stats["up_norms"].append(stats["up_norm"][oe]); all_stats["down_norms"].append(stats["down_rms"][oe])
            all_stats["activation_rms"].append(stats["act_rms"][oe]); all_stats["sensitivity"].append(stats["sensitivity"][oe])
            for key in ("gate_preact_rms", "gate_act_rms", "up_act_rms", "gate_act_q90", "up_act_q90"):
                all_stats[key].append(stats[key][oe])
            all_stats["down_max"].append(stats["down_max"][oe]); all_stats["down_q10"].append(stats["down_q10"][oe]); all_stats["down_q50"].append(stats["down_q50"][oe]); all_stats["down_q90"].append(stats["down_q90"][oe]); all_stats["gate_norms"].append(stats["gate_norm"][oe]); all_stats["contrib_norms"].append(stats["contrib_norm"][oe])
            all_stats["scale_vectors"].append(np.stack([scales[k][oe] for k in ("identity", "downrms", "joint", "sensitivity")]))
            all_stats["slots"].append(int(stats["slots"][oe]))
            for aname, arr in (("down_rms", stats["down_rms"][oe]), ("up_norm", stats["up_norm"][oe]), ("act_rms", stats["act_rms"][oe]), ("sensitivity", stats["sensitivity"][oe])):
                corr_rows.append({"layer": layer, "expert": ex, "metric": aname, "mean": float(arr.mean()), "p90": float(np.quantile(arr, .9)), "max": float(arr.max()), "cv": float(arr.std() / max(arr.mean(), 1e-12))})

            # Calibration-only covariance and slots for this expert.
            calse = slots_for_one(cal_slots, oe)
            if len(calse["token"]) < 4:
                print(f"skip layer {layer} expert {ex}: only {len(calse['token'])} calibration slots", flush=True)
                continue
            xc = x[calse["token"]].double(); wc = calse["prob"].double()[:, None]
            hx = ((xc * wc).T @ xc).numpy() / max(float(wc.sum()), 1e-12) + np.eye(2048) * 1e-8
            gc = xc @ torch.tensor(gate[oe]).double().T; uc = xc @ torch.tensor(up[oe]).double().T
            hc = torch.nn.functional.silu(gc) * uc
            hh = (((hc * wc).T @ hc).numpy() / max(float(wc.sum()), 1e-12)) + np.eye(512) * 1e-8
            xcov = np.diag(hx).astype(np.float32); hcov = np.diag(hh).astype(np.float32)
            se_by_split = {"validation": slots_for_one(val_slots, oe), "test": slots_for_one(test_slots, oe)}
            refs = {}
            for sp, se in se_by_split.items():
                if len(se["token"]):
                    refs[sp] = exact_slot_outputs(x, se, gate[oe][None], up[oe][None], down[oe][None])

            perm = np.argsort(-stats["sensitivity"][oe])
            variants = {
                "identity": (np.ones(512, np.float32), None), "downrms": (scales["downrms"][oe], None),
                "joint": (scales["joint"][oe], None), "sensitivity": (scales["sensitivity"][oe], None),
                "perm_sens": (np.ones(512, np.float32), perm), "joint_perm": (scales["joint"][oe], perm),
            }
            for vname, (svec, pvec) in variants.items():
                gg, uu, dd = apply_scale(gate[oe], up[oe], down[oe], svec, pvec)
                gb, ub, db = map(bf16_np, (gg, uu, dd))
                hh_variant = hh * np.outer(svec.astype(np.float64), svec.astype(np.float64))
                if pvec is not None:
                    hh_variant = hh_variant[np.ix_(pvec, pvec)]
                hcov_variant = np.diag(hh_variant).astype(np.float32)
                # Exact algebra and BF16-rounding drift before quantization.
                for meth, mats, nominal_bpw, stored_bytes in (("exact_fp32", (gg, uu, dd), 32.0, 12582912), ("bf16rounded", (gb, ub, db), 16.0, 6291456)):
                    for sp, ref in refs.items():
                        se = se_by_split[sp]
                        pred, err = eval_mats(x, se, ref, *mats)
                        rd_rows.append({"layer": layer, "expert": ex, "projection": "joint", "method": f"reparam_{vname}_{meth}", "bytes": stored_bytes, "original_parameters": orig_params_per_expert, "bpw": nominal_bpw, "validation_error": float(err.mean()) if sp == "validation" else "", "test_error": float(err.mean()) if sp == "test" else "", "p90": float(np.quantile(err, .9)), "sample_count": len(err)})
                        if meth == "bf16rounded" and vname in ("identity", "joint", "perm_sens", "joint_perm"):
                            for i in range(len(err)):
                                tok = int(se["token"][i])
                                tok_rows.append({"sequence_id": tok // 512, "position": tok % 512, "domain": row_domain[tok], "layer": layer, "method": f"reparam_{vname}_bf16rounded", "reference_norm": float(ref[i].norm()), "residual_norm": float((pred[i]-ref[i]).norm()), "routing_weight": float(se["prob"][i]), "error": float(err[i])})

                methods = ["scalar1", "qmoe1"]
                if vname in ("identity", "joint"):
                    methods += ["scalar_mixed15", "scalar_mixed20", "scalar2"]
                if vname in ("identity", "joint") and oe < args.trellis_experts and (args.trellis_layer < 0 or layer == args.trellis_layer):
                    methods += ["trellis1_upstream_ldlq"]
                for meth in methods:
                    if meth.startswith("scalar"):
                        q = quantize_scalar(gb, ub, db, xcov, hcov_variant, meth)
                        qg, qu, qd, bytesd = q["gate"], q["up"], q["down"], q["bytes"]
                        totalb = int(sum(bytesd.values()))
                    elif meth == "qmoe1":
                        widths = np.ones((gb.size + ub.size + db.size) // 256, dtype=np.uint8)
                        dqs, acc = quantize_scalar_candidate([gb, ub, db], widths)
                        qg, qu, qd = dqs
                        totalb = int(acc["total_bytes"])
                        bytesd = {"gate": totalb / 3, "up": totalb / 3, "down": totalb / 3}
                    else:
                        k = 1 if meth.startswith("trellis1") else 2
                        qm, bytesd = upstream_trellis(gb, ub, db, hx, hh_variant, k)
                        qg, qu, qd = qm["gate"], qm["up"], qm["down"]
                        totalb = int(sum(bytesd[p] for p in ("gate", "up", "down")))
                    for proj, arr in (("gate", qg), ("up", qu), ("down", qd)):
                        orig = {"gate": gb, "up": ub, "down": db}[proj]
                        local = float(np.sqrt(((arr - orig) ** 2).mean()) / (np.sqrt((orig ** 2).mean()) + 1e-12))
                        pb = float(bytesd[proj])
                        rd_rows.append({"layer": layer, "expert": ex, "projection": proj, "method": f"{meth}_{vname}", "bytes": int(np.ceil(pb)), "original_parameters": orig.size, "bpw": 8*pb/orig.size, "validation_error": local, "test_error": local, "p90": "", "sample_count": sum(len(refs[sp]) for sp in refs)})
                    for sp, ref in refs.items():
                        se = se_by_split[sp]
                        pred, err = eval_mats(x, se, ref, qg, qu, qd)
                        rd_rows.append({"layer": layer, "expert": ex, "projection": "joint", "method": f"{meth}_{vname}", "bytes": totalb, "original_parameters": orig_params_per_expert, "bpw": 8*totalb/orig_params_per_expert, "validation_error": float(err.mean()) if sp == "validation" else "", "test_error": float(err.mean()) if sp == "test" else "", "p90": float(np.quantile(err, .9)), "sample_count": len(err)})
                        for i in range(len(err)):
                            tok = int(se["token"][i])
                            tok_rows.append({"sequence_id": tok // 512, "position": tok % 512, "domain": row_domain[tok], "layer": layer, "method": f"{meth}_{vname}", "reference_norm": float(ref[i].norm()), "residual_norm": float((pred[i]-ref[i]).norm()), "routing_weight": float(se["prob"][i]), "error": float(err[i])})
                        if sp == "validation" and meth in ("scalar1", "trellis1_upstream_ldlq") and len(residuals) < 256:
                            take = min(8, len(err))
                            residuals.append({"layer": layer, "expert": ex, "method": f"{meth}_{vname}", "token": se["token"][:take].numpy(), "position": (se["token"][:take] % 512).numpy(), "residual": (pred[:take]-ref[:take]).half().numpy(), "routing_weight": se["prob"][:take].numpy()})
            print(f"layer {layer} expert {ex} done {time.time()-t0:.1f}s", flush=True)
        audit["layers"][str(layer)] = {"selected_experts": selected, "calibration_frequency": freq[selected].tolist(), "weight_hashes": wh, "router_sha256": sha(router_bytes), "x_sha256": sha(x.numpy().astype(np.float32).tobytes()), "ids_sha256": sha(ids.numpy().astype(np.int32).tobytes())}
        print(f"layer {layer} done {time.time()-t0:.1f}s", flush=True)
    np.savez_compressed(OUT / "CHANNEL_STATS.npz",
        layer_ids=np.asarray(all_stats["layer_ids"], np.int16), expert_ids=np.asarray(all_stats["expert_ids"], np.int16),
        up_norms=np.asarray(all_stats["up_norms"], np.float32), down_norms=np.asarray(all_stats["down_norms"], np.float32),
        down_max=np.asarray(all_stats["down_max"], np.float32), down_q10=np.asarray(all_stats["down_q10"], np.float32), down_q50=np.asarray(all_stats["down_q50"], np.float32), down_q90=np.asarray(all_stats["down_q90"], np.float32), gate_norms=np.asarray(all_stats["gate_norms"], np.float32), contrib_norms=np.asarray(all_stats["contrib_norms"], np.float32),
        activation_rms=np.asarray(all_stats["activation_rms"], np.float32), gate_preact_rms=np.asarray(all_stats["gate_preact_rms"], np.float32),
        gate_act_rms=np.asarray(all_stats["gate_act_rms"], np.float32), up_act_rms=np.asarray(all_stats["up_act_rms"], np.float32),
        gate_act_q90=np.asarray(all_stats["gate_act_q90"], np.float32), up_act_q90=np.asarray(all_stats["up_act_q90"], np.float32),
        sensitivity=np.asarray(all_stats["sensitivity"], np.float32),
        scale_vectors=np.asarray(all_stats["scale_vectors"], np.float32), calibration_slots=np.asarray(all_stats["slots"], np.int32))
    with (OUT / "RATE_DISTORTION.csv").open("w", newline="") as f:
        fields = ["layer", "expert", "projection", "method", "bytes", "original_parameters", "bpw", "validation_error", "test_error", "p90", "sample_count"]
        w = csv.DictWriter(f, fields, lineterminator="\n"); w.writeheader(); w.writerows(rd_rows)
    with (OUT / "TOKENWISE_ERRORS.csv").open("w", newline="") as f:
        fields = ["sequence_id", "position", "domain", "layer", "method", "reference_norm", "residual_norm", "routing_weight", "error"]
        w = csv.DictWriter(f, fields, lineterminator="\n"); w.writeheader(); w.writerows(tok_rows)
    with (OUT / "CHANNEL_METRIC_SUMMARY.csv").open("w", newline="") as f:
        fields = ["layer", "expert", "metric", "mean", "p90", "max", "cv"]
        w = csv.DictWriter(f, fields, lineterminator="\n"); w.writeheader(); w.writerows(corr_rows)
    # Global calibration-only correlations across all measured expert channels.
    if all_stats["sensitivity"]:
        mats = {
            "down_rms": np.concatenate(all_stats["down_norms"]), "up_norm": np.concatenate(all_stats["up_norms"]),
            "activation_rms": np.concatenate(all_stats["activation_rms"]), "gate_preact_rms": np.concatenate(all_stats["gate_preact_rms"]),
            "gate_act_rms": np.concatenate(all_stats["gate_act_rms"]), "up_act_rms": np.concatenate(all_stats["up_act_rms"]),
            "sensitivity": np.concatenate(all_stats["sensitivity"]),
            "contrib_norm": np.concatenate(all_stats["contrib_norms"]),
        }
        corr = {}
        keys = list(mats)
        for a in keys:
            corr[a] = {}
            for b in keys:
                xa, xb = mats[a], mats[b]
                corr[a][b] = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() and xb.std() else 0.0
        audit["channel_pearson_correlations"] = corr
        audit["channel_summary"] = {k: {"mean": float(v.mean()), "p90": float(np.quantile(v, .9)), "max": float(v.max()), "cv": float(v.std() / max(v.mean(), 1e-12)), "max_over_mean": float(v.max() / max(v.mean(), 1e-12))} for k, v in mats.items()}
    audit["wall_time_s"] = time.time() - t0
    write_json(OUT / "DATA_AUDIT.json", audit)
    flat = {"count": int(sum(len(r["token"]) for r in residuals)), "group_count": len(residuals)}
    if residuals:
        whcat = "".join(x for layer in audit["layers"].values() for tup in layer["weight_hashes"] for x in tup[1:])
        repeats = [len(r["token"]) for r in residuals]
        x_hashes = [audit["layers"][str(r["layer"])]["x_sha256"] for r in residuals]
        ids_hashes = [audit["layers"][str(r["layer"])]["ids_sha256"] for r in residuals]
        flat.update({
            "layers": np.array([r["layer"] for r, n in zip(residuals, repeats) for _ in range(n)]),
            "experts": np.array([r["expert"] for r, n in zip(residuals, repeats) for _ in range(n)]),
            "methods": np.array([r["method"] for r, n in zip(residuals, repeats) for _ in range(n)]),
            "tokens": np.concatenate([r["token"] for r in residuals]),
            "sequences": np.concatenate([r["token"] // 512 for r in residuals]),
            "positions": np.concatenate([r["position"] for r in residuals]), "routing_weights": np.concatenate([r["routing_weight"] for r in residuals]),
            "residuals": np.concatenate([r["residual"] for r in residuals]), "reference_weights_sha256": sha(whcat.encode()),
            "activation_x_sha256": np.array([h for h, n in zip(x_hashes, repeats) for _ in range(n)]),
            "activation_ids_sha256": np.array([h for h, n in zip(ids_hashes, repeats) for _ in range(n)]),
        })
    np.savez_compressed(OUT / "POSITION_ALIGNED_RESIDUALS.npz", **flat)
    print("done", time.time()-t0, flush=True)


if __name__ == "__main__":
    main()
