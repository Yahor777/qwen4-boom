#!/usr/bin/env python3
"""Deterministic Phase 2D budget calculations; no model download or GPU use."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIB = 2**30
ROWS = 160_003_584
# Exact routed-expert element count from checkpoint tensor shapes:
# 40 layers * 256 experts * (gate_up 1024x2048 + down 2048x512).
EXPERT_PARAMS = 40 * 256 * (1024 * 2048 + 2048 * 512)


def gb(x: float) -> float:
    return x / 1e9


def gib(x: float) -> float:
    return x / GIB


def core_decomposition() -> dict:
    rows = json.loads((ROOT / "results/phase2/core_gguf_tensor_sizes.json").read_text())
    cat = Counter()
    for x in rows:
        n = x["name"]
        b = x["n_bytes"]
        m = re.match(r"blk\.(\d+)\.", n)
        layer = int(m.group(1)) if m else None
        if layer is not None and layer < 40 and re.search(r"\.ffn_(gate|up|down)_exps\.weight$", n):
            c = "main_routed_experts_l0_39"
        elif layer is not None and layer >= 40 and re.search(r"\.ffn_(gate|up|down)_exps\.weight$", n):
            c = "mtp_routed_experts_blk40"
        elif layer is not None and layer >= 40:
            c = "mtp_nonexpert_blk40"
        elif "ffn_" in n and "shexp" in n:
            c = "shared_experts"
        elif "ffn_gate_inp" in n:
            c = "routers"
        elif n.startswith("token_embd"):
            c = "token_embedding"
        elif n.startswith("output.weight"):
            c = "lm_head"
        elif n.startswith("output_hc"):
            c = "output_hyperconnection"
        elif ".ple_" in n:
            c = "ple_projections"
        elif ".ssm" in n or "attn_qkv_gate" in n:
            c = "linear_attention"
        elif ".attn_" in n or ".indexer." in n:
            c = "full_attention_indexer"
        elif ".hc_" in n:
            c = "hyperconnections"
        else:
            raise ValueError(f"uncategorized tensor {n}")
        cat[c] += b
    total = sum(cat.values())
    main = cat["main_routed_experts_l0_39"]
    mtp = cat["mtp_routed_experts_blk40"] + cat["mtp_nonexpert_blk40"]
    dense_per_token = (
        cat["linear_attention"]
        + cat["full_attention_indexer"]
        + cat["hyperconnections"]
        + cat["shared_experts"]
        + cat["routers"]
        + cat["ple_projections"]
        + cat["output_hyperconnection"]
    )
    routed_per_token = main * 8 / 256
    active = dense_per_token + cat["lm_head"] + routed_per_token
    return {
        "bytes": dict(cat),
        "total_core_incl_mtp_bytes": total,
        "core_excl_mtp_bytes": total - mtp,
        "nonexpert_excl_mtp_bytes": total - main - mtp,
        "main_routed_bits_per_param": main * 8 / EXPERT_PARAMS,
        "dense_layer_bytes_per_token": dense_per_token,
        "lm_head_bytes_per_token": cat["lm_head"],
        "routed_bytes_per_token_top8": routed_per_token,
        "active_compressed_weight_bytes_per_token": active,
    }


def ple() -> dict:
    out = {}
    for name, bpr in [("bf16", 256), ("scalar2", 34), ("scalar1", 18), ("vq4d4", 16)]:
        b = ROWS * bpr
        out[name] = {"bytes_per_row": bpr, "bytes": b, "decimal_gb": gb(b), "gib": gib(b)}
    return out


def kv() -> dict:
    kv_bpt = 10 * 2 * 2 * 256 * 2
    idx_bpt = 10 * (128 * 2) / 4
    out = {"kv_bytes_per_token": kv_bpt, "indexer_bytes_per_token": idx_bpt, "contexts": {}}
    for label, length in [("128k", 128 * 1024), ("1m", 1_048_576)]:
        ctx = {}
        for q, bits in [("bf16", 16), ("q8", 8), ("q4", 4), ("q2", 2)]:
            full = length * kv_bpt * bits / 16
            idx = length * idx_bpt
            ctx[q] = {
                "full_kv_bytes": full,
                "kv_plus_bf16_indexer_bytes": full + idx,
                "kv_plus_bf16_indexer_gib": gib(full + idx),
            }
        ctx["attention_scan_bytes_per_token"] = length * idx_bpt + 2048 * kv_bpt
        out["contexts"][label] = ctx
    out["constant_linear_state_bytes"] = 30 * 32 * 128 * 128 * 4 + 30 * 8192 * 4 * 2 + 8192 * 9 * 2 + 2 * 8
    return out


def expert_storage(nonexpert: float, ple_vq: float) -> dict:
    variants = []
    for e, width, bits in [(64, 1.0, 3), (128, 1.0, 2), (64, 0.5, 3), (32, 0.5, 4)]:
        expert = EXPERT_PARAMS * (e / 256) * width * bits / 8
        variants.append({
            "experts": e,
            "width_fraction": width,
            "bits": bits,
            "expert_bytes": expert,
            "nominal_total_with_vq_ple_bytes": expert + nonexpert + ple_vq,
        })
    budgets = {}
    for name, ple_bytes in [("vq4d4", ple_vq), ("scalar1", ROWS * 18), ("scalar2", ROWS * 34)]:
        budget = 10e9 - nonexpert - ple_bytes
        budgets[name] = {"expert_budget_bytes": budget, "effective_bits_per_param": budget * 8 / EXPERT_PARAMS}
    return {"variants": variants, "strict_10gb_expert_budgets": budgets}


def residency(core: dict, p: dict, k: dict, exp: dict) -> dict:
    state_gib = k["constant_linear_state_bytes"] / GIB
    q4kv128_gib = k["contexts"]["128k"]["q4"]["kv_plus_bf16_indexer_gib"]
    rows = {}
    current_vq = core["core_excl_mtp_bytes"] + p["vq4d4"]["bytes"]
    current_s2 = core["core_excl_mtp_bytes"] + p["scalar2"]["bytes"]
    rows["current_excl_mtp_vq_ple"] = {
        "weights_ple_gib": gib(current_vq),
        "with_q4kv128_state_gib": gib(current_vq) + q4kv128_gib + state_gib,
    }
    rows["current_excl_mtp_scalar2_ple"] = {
        "weights_ple_gib": gib(current_s2),
        "with_q4kv128_state_gib": gib(current_s2) + q4kv128_gib + state_gib,
    }
    for v in exp["variants"]:
        name = f"trained_e{v['experts']}_width{v['width_fraction']}_{v['bits']}bit_vq_ple"
        rows[name] = {
            "weights_ple_gib": gib(v["nominal_total_with_vq_ple_bytes"]),
            "with_q4kv128_state_gib": gib(v["nominal_total_with_vq_ple_bytes"]) + q4kv128_gib + state_gib,
        }
    return rows


def main() -> None:
    core = core_decomposition()
    p = ple()
    k = kv()
    exp = expert_storage(core["nonexpert_excl_mtp_bytes"], p["vq4d4"]["bytes"])
    active_gbs = core["active_compressed_weight_bytes_per_token"] / 1e9
    out = {
        "units": "bytes plus decimal GB and binary GiB where marked; unbatched single-stream token unless noted",
        "core": core,
        "ple": p,
        "kv_cache": k,
        "expert_storage": exp,
        "memory_residency_gib": residency(core, p, k, exp),
        "first_order_weight_bandwidth_upper_bounds": {
            "ddr4_3200_dual_channel_51p2gbps_tokens_per_s": 51.2 / active_gbs,
            "rx570_224gbps_tokens_per_s": 224.0 / active_gbs,
        },
    }
    path = Path(__file__).with_name("budget_calculations.json")
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(path)


if __name__ == "__main__":
    main()
