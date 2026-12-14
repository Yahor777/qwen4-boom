#!/usr/bin/env python3
"""Sweep-aware first-order compressed-experts traffic sensitivity on owner q3d6 MCT1 trace.

This is not a quality proof and not a strict ceiling. It replays only complete
40-layer decode sweeps from the homogeneous owner RX570/q3d6 trace, truncating
each token to the first km routing-priority expert IDs.
"""
import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "runtime/boom_final/tools"))
from parse_moe_cache_trace import parse
from simulate_moe_cache_policy import class_lru

EXPERT_PAIR_BYTES = 901_120 + 450_560
CE_FP16_BYTES_PER_EXPERT_LAYER = (2048 + 512 + 2048) * 2
CE_FP16_TOTAL_BYTES = CE_FP16_BYTES_PER_EXPERT_LAYER * 256 * 40


def complete_decode_sweeps(trace):
    decode = [r for r in trace["records"] if r["n_ids"] == trace["n_expert_used"]]
    sweeps = []
    i = 0
    n_layers = trace["n_layers"]
    while i + n_layers <= len(decode):
        chunk = decode[i:i+n_layers]
        if [r["layer"] for r in chunk] == list(range(n_layers)):
            sweeps.append(chunk)
            i += n_layers
        else:
            i += 1
    flat = [r for sweep in sweeps for r in sweep]
    return sweeps, flat, len(decode)


def truncate_records(records, km):
    if km == 8:
        return [dict(r) for r in records]
    return [{"layer": r["layer"], "n_used": km, "n_ids": km, "ids": r["ids"][:km]} for r in records]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=str(REPO / "results/boom_final/windows_streaming_rx570_20261212/pdh_server_moe_cache_trace.mct"))
    ap.add_argument("--out", default=str(Path(__file__).with_name("COMPRESSED_EXPERT_TRAFFIC_SENSITIVITY_V2.json")))
    args = ap.parse_args()

    trace_path = Path(args.trace)
    trace = parse(trace_path)
    if len(trace["groups"]) != 1 or trace["groups"][0]["expert_component_bytes"] != [901120, 450560]:
        raise SystemExit("v2 replay expects the homogeneous owner q3d6-style trace with expert components [901120,450560]")

    sweeps, flat, decode_record_count = complete_decode_sweeps(trace)
    if not sweeps:
        raise SystemExit("no complete decode sweeps found")
    n_layers = trace["n_layers"]
    n_expert = trace["groups"][0]["n_expert"]
    tokens = len(sweeps)

    rows = []
    for cache_mib in [1024, 2048, 3072]:
        for vector_charge in ["no_vector_capacity_charge", "fp16_vectors_resident_within_same_vram_budget"]:
            cache_bytes = cache_mib * 1024 * 1024
            effective_cache_bytes = cache_bytes
            if vector_charge == "fp16_vectors_resident_within_same_vram_budget":
                effective_cache_bytes = max(0, cache_bytes - CE_FP16_TOTAL_BYTES)
            # Runtime keeps an extra terminal slot per component; one slot is a conservative small correction.
            slots = max(1, effective_cache_bytes // EXPERT_PAIR_BYTES - 1)
            arm = {"cache_mib": cache_mib, "vector_capacity_charge": vector_charge, "effective_cache_bytes": effective_cache_bytes, "slots": slots, "km": {}}
            for km in [8, 4, 2, 1]:
                rr = truncate_records(flat, km)
                res = class_lru(rr, n_layers, n_expert, slots, EXPERT_PAIR_BYTES, 128.0)
                aux = 8 - km
                vector_gather_bytes = aux * CE_FP16_BYTES_PER_EXPERT_LAYER * n_layers
                arm["km"][str(km)] = {
                    "misses": res["misses"],
                    "hits": res["hits"],
                    "hit_rate": res["hits"] / (res["hits"] + res["misses"]),
                    "full_expert_miss_mb_per_token": res["miss_bytes"] / tokens / 1e6,
                    "resident_vector_gather_mb_per_token": vector_gather_bytes / 1e6,
                }
            rows.append(arm)

    out = {
        "schema": "qwen4boom.compressed-experts-traffic-sensitivity.v2",
        "status": "SWEEP_AWARE_FIRST_ORDER_ID_ONLY_SENSITIVITY_NOT_QUALITY_OR_STRICT_PROOF",
        "trace": str(trace_path),
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "trace_scope": "owner RX570/q3d6 homogeneous MCT1 trace; pdh_server and warm_server files are byte-identical copies, so this is one independent short target trace",
        "decode_record_count_nids8": decode_record_count,
        "complete_decode_sweeps": tokens,
        "complete_decode_records": len(flat),
        "dropped_partial_or_prompt_tail_records": decode_record_count - len(flat),
        "method": [
            "only complete consecutive layer0..39 decode sweeps with n_ids==8 are replayed",
            "cache starts cold because prompt/partial records are excluded; this is conservative for miss traffic but not a steady-state proof",
            "for km<8 only the first km descending routing-priority IDs require full expert reads; remaining positions are assumed replaced by compressed vectors",
            "routing sequence and token sequence are fixed even though hidden-state modulation would change them in a real compressed model",
            "ClassLRU half-life128 replay, homogeneous expert pair bytes 1351680, cpu_share0 immediate-admission idealization",
            "capacity subtracts one terminal slot; fp16 vector-resident scenario deducts the vector bank from the same cache/VRAM budget",
        ],
        "expert_pair_bytes": EXPERT_PAIR_BYTES,
        "compressed_vector_bank": {
            "fp16_bytes_per_expert_layer": CE_FP16_BYTES_PER_EXPERT_LAYER,
            "fp16_total_bytes": CE_FP16_TOTAL_BYTES,
            "note": "vector gathers are resident-memory traffic, not SSD traffic; they are reported separately and not added to physical disk bytes",
        },
        "results": rows,
        "interpretation_limit": "large reductions indicate potential sensitivity only. Quality, changed routing, generation drift, dispatch overhead, vector quantization, post-requantization, cache warm state, and end-to-end speed remain unproven.",
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(out_path), "complete_decode_sweeps": tokens, "sha256_input": out["trace_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
