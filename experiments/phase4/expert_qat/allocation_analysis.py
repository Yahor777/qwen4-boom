#!/usr/bin/env python3
"""Storage-floor and prototype precision-allocation analysis for E256 experts.

The allocator uses Phase 3 importance rows as input when supplied.  Its quality
model is only a scalar surrogate: it is not end-to-end evidence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qat_core import packed_size_bytes  # noqa: E402

GATE_UP_SHAPE = (1024, 2048)
DOWN_SHAPE = (2048, 512)
PARAMS_PER_EXPERT = GATE_UP_SHAPE[0] * GATE_UP_SHAPE[1] + DOWN_SHAPE[0] * DOWN_SHAPE[1]
EXPERTS_PER_LAYER = 256
LAYERS = 40
TOTAL_EXPERTS = EXPERTS_PER_LAYER * LAYERS
TOTAL_PARAMS = PARAMS_PER_EXPERT * TOTAL_EXPERTS
# Same strict component accounting used in Phase 3 architecture audit, decimal GB.
STRICT_EXPERT_BUDGET_BYTES = int(4.508783104 * 1e9)
ORIGINAL_CHECKPOINT_PAYLOAD_BYTES = 113_646_523_896
EXPERTS_BF16_BYTES = TOTAL_PARAMS * 2
NONEXPERT_INCLUDING_PLE_BF16_BYTES = ORIGINAL_CHECKPOINT_PAYLOAD_BYTES - EXPERTS_BF16_BYTES
PLE_BF16_BYTES = 160_003_584 * 128 * 2
OTHER_NONEXPERT_BF16_BYTES = NONEXPERT_INCLUDING_PLE_BF16_BYTES - PLE_BF16_BYTES
COMPLETE_TARGET_BYTES = 10_000_000_000
# Conservative complete-model floor: keep all non-expert BF16 tensors unchanged and
# imagine PLE were free. Runtime metadata is not even included here.
EXPERT_BYTES_LEFT_IF_PLE_FREE = COMPLETE_TARGET_BYTES - OTHER_NONEXPERT_BF16_BYTES


def expert_bytes(kind: str, bits: int, group: int) -> int:
    return packed_size_bytes(kind, GATE_UP_SHAPE, bits, group) + packed_size_bytes(kind, DOWN_SHAPE, bits, group)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


KIND_TO_ID = {"affine": 0, "nonuniform": 1}


def allocation_table_size(num_experts: int) -> int:
    raw = 64 + 8 * num_experts
    return raw + ((-raw) % 64)


def write_allocation_table(path: Path, assignments: list[dict]) -> int:
    payload = bytearray(64)
    payload[:8] = b"QTALOC1\0"
    struct.pack_into("<II", payload, 8, 1, len(assignments))
    for row in assignments:
        payload.extend(struct.pack(
            "<HHBBH",
            int(row["layer"]),
            int(row["expert"]),
            KIND_TO_ID[row["kind"]],
            int(row["bits"]),
            int(row["group"]),
        ))
    payload.extend(b"\0" * ((-len(payload)) % 64))
    path.write_bytes(bytes(payload))
    expected = allocation_table_size(len(assignments))
    if len(payload) != expected:
        raise AssertionError((len(payload), expected))
    return len(payload)


def load_importance(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "layer": int(row["layer"]),
                "expert": int(row["expert"]),
                "count": float(row["count"]),
                "output_influence": float(row["output_influence_proxy"]),
            })
    return rows


def allocate(rows: list[dict], budget_bytes: int, formats: list[dict], layer_relative: bool) -> dict:
    # Scalar surrogate error coefficients anchored to Phase 3 mean relative RMS:
    # q2=0.348, q3=0.223, q4=0.104. This is a storage/screen allocation model,
    # not learned per-expert end-to-end sensitivity.
    anchored = {"affine": {2: 1.0, 3: 0.223 / 0.348, 4: 0.104 / 0.348}, "nonuniform": {2: 1.0, 3: 0.75, 4: 0.35}}
    if layer_relative:
        layer_max = {}
        for r in rows:
            layer_max[r["layer"]] = max(layer_max.get(r["layer"], 0.0), r["output_influence"])
        weights = [r["output_influence"] / max(layer_max[r["layer"]], 1e-30) for r in rows]
    else:
        weights = [r["output_influence"] for r in rows]

    base = formats[0]
    assignments = [base.copy() for _ in rows]
    base_cost = expert_bytes(base["kind"], base["bits"], base["group"])
    total = base_cost * len(rows)
    table_bytes = allocation_table_size(len(rows))
    weight_budget = budget_bytes - table_bytes
    # Greedy independent upgrades by surrogate error reduction per added byte.
    # A heap avoids the quadratic scan over 10k experts for every accepted upgrade.
    import heapq

    def upgrade_option(i: int):
        cur = assignments[i]
        cur_idx = formats.index(cur)
        if cur_idx + 1 >= len(formats):
            return None
        nxt = formats[cur_idx + 1]
        cur_err = anchored[cur["kind"]].get(cur["bits"], 1.0)
        nxt_err = anchored[nxt["kind"]].get(nxt["bits"], cur_err)
        if nxt_err >= cur_err:
            return None
        dc = expert_bytes(nxt["kind"], nxt["bits"], nxt["group"]) - expert_bytes(cur["kind"], cur["bits"], cur["group"])
        ratio = weights[i] * (cur_err - nxt_err) / max(dc, 1)
        return ratio, i, cur_idx, nxt, dc

    heap = []
    for i in range(len(rows)):
        opt = upgrade_option(i)
        if opt is not None:
            ratio, i2, cur_idx, _nxt, _dc = opt
            heapq.heappush(heap, (-ratio, i2, cur_idx))
    while heap:
        neg_ratio, i, cur_idx = heapq.heappop(heap)
        if formats.index(assignments[i]) != cur_idx:
            continue
        opt = upgrade_option(i)
        if opt is None:
            continue
        _ratio, _i, _cur_idx, nxt, dc = opt
        if total + dc > weight_budget:
            break
        assignments[i] = nxt.copy()
        total += dc
        opt = upgrade_option(i)
        if opt is not None:
            ratio, i2, cur_idx2, _nxt, _dc = opt
            heapq.heappush(heap, (-ratio, i2, cur_idx2))

    counts = {}
    for a in assignments:
        key = f"{a['kind']}_q{a['bits']}_g{a['group']}"
        counts[key] = counts.get(key, 0) + 1
    err = sum(weights[i] * anchored[assignments[i]["kind"]].get(assignments[i]["bits"], 1.0) for i in range(len(rows)))
    norm = sum(weights) or 1.0
    total_with_table = total + table_bytes
    return {
        "fits_budget": total_with_table <= budget_bytes,
        "fits_budget_weights_only": total <= budget_bytes,
        "fits_budget_including_allocation_table": total_with_table <= budget_bytes,
        "total_bytes": total,
        "allocation_table_bytes": table_bytes,
        "total_bytes_including_allocation_table": total_with_table,
        "total_gb_decimal": total / 1e9,
        "total_gb_decimal_including_allocation_table": total_with_table / 1e9,
        "budget_bytes": budget_bytes,
        "allocation_counts": counts,
        "weighted_surrogate_error_mean": err / norm,
        "assignments": [
            {**rows[i], "kind": assignments[i]["kind"], "bits": assignments[i]["bits"], "group": assignments[i]["group"], "bytes": expert_bytes(assignments[i]["kind"], assignments[i]["bits"], assignments[i]["group"])}
            for i in range(len(rows))
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance-csv", default="")
    ap.add_argument("--out", default="results/phase4/expert_qat")
    args = ap.parse_args()
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    formats = [
        {"kind": "nonuniform", "bits": 2, "group": 128},
        {"kind": "affine", "bits": 3, "group": 128},
        {"kind": "affine", "bits": 4, "group": 128},
    ]
    uniform = []
    for kind in ("affine", "nonuniform"):
        for bits in (2, 3, 4):
            for group in (64, 128, 256):
                per = expert_bytes(kind, bits, group)
                uniform.append({
                    "kind": kind,
                    "bits": bits,
                    "group": group,
                    "bytes_per_expert": per,
                    "effective_bits_per_param": per * 8 / PARAMS_PER_EXPERT,
                    "e256_total_bytes": per * TOTAL_EXPERTS,
                    "e256_total_gb_decimal": per * TOTAL_EXPERTS / 1e9,
                    "e160_total_bytes": per * 160 * LAYERS,
                    "e160_total_gb_decimal": per * 160 * LAYERS / 1e9,
                    "fits_strict_phase3_expert_budget": per * TOTAL_EXPERTS <= STRICT_EXPERT_BUDGET_BYTES,
                    "evidence_type": "PROJECTED",
                })

    minimum_per_expert = min(x["bytes_per_expert"] for x in uniform)
    strict_bits_needed = STRICT_EXPERT_BUDGET_BYTES * 8 / TOTAL_PARAMS
    payload = {
        "params_per_expert": PARAMS_PER_EXPERT,
        "total_experts": TOTAL_EXPERTS,
        "total_params": TOTAL_PARAMS,
        "strict_phase3_expert_budget_bytes": STRICT_EXPERT_BUDGET_BYTES,
        "strict_budget_required_average_bits_per_param": strict_bits_needed,
        "complete_model_accounting": {
            "original_checkpoint_payload_bytes": ORIGINAL_CHECKPOINT_PAYLOAD_BYTES,
            "expert_weights_bf16_bytes": EXPERTS_BF16_BYTES,
            "nonexpert_including_ple_bf16_bytes": NONEXPERT_INCLUDING_PLE_BF16_BYTES,
            "ple_bf16_bytes": PLE_BF16_BYTES,
            "other_nonexpert_bf16_bytes": OTHER_NONEXPERT_BF16_BYTES,
            "target_bytes": COMPLETE_TARGET_BYTES,
            "expert_bytes_left_if_ple_free_and_other_nonexpert_bf16": EXPERT_BYTES_LEFT_IF_PLE_FREE,
            "required_average_bits_per_expert_param_for_that_floor": EXPERT_BYTES_LEFT_IF_PLE_FREE * 8 / TOTAL_PARAMS,
            "minimum_possible_1bit_no_metadata_e256_bytes": TOTAL_PARAMS // 8,
            "interpretation": "even an impossible zero-cost PLE and byte-exact 1-bit expert payload cannot meet this conservative floor; real formats also need scales, headers, padding, embeddings/PLE/runtime metadata",
        },
        "minimum_implemented_uniform_e256_gb_decimal": minimum_per_expert * TOTAL_EXPERTS / 1e9,
        "minimum_implemented_uniform_e256_bytes": minimum_per_expert * TOTAL_EXPERTS,
        "storage_floor_verdict": "E256 cannot fit the Phase 3 strict expert budget with any implemented q2/q3/q4 format; even uniform nonuniform-q2-g128 exceeds it before quality validation",
        "uniform": uniform,
        "evidence_type": "ANALYTICAL",
    }

    if args.importance_csv:
        path = Path(args.importance_csv)
        rows = load_importance(path)
        if len(rows) != TOTAL_EXPERTS:
            raise ValueError(f"expected {TOTAL_EXPERTS} importance rows, got {len(rows)}")
        payload["importance_input"] = {"path": str(path), "sha256": sha256_file(path), "rows": len(rows)}
        scenarios = {}
        for name, budget in {
            "strict_phase3_expert_budget": STRICT_EXPERT_BUDGET_BYTES,
            "expert_only_10gb_reference": 10_000_000_000,
        }.items():
            for objective in ("global_energy", "layer_relative"):
                result = allocate(rows, budget, formats, layer_relative=(objective == "layer_relative"))
                # Keep full assignments in CSV, not in the summary JSON.
                assignments = result.pop("assignments")
                scenarios[f"{name}_{objective}"] = result
                csv_path = outdir / f"allocation_{name}_{objective}.csv"
                with csv_path.open("w", newline="") as f:
                    fields = ["layer", "expert", "kind", "bits", "group", "bytes", "count", "output_influence"]
                    wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                    wr.writeheader()
                    for row in assignments:
                        wr.writerow({k: row[k] for k in fields})
                bin_path = outdir / f"allocation_{name}_{objective}.bin"
                written = write_allocation_table(bin_path, assignments)
                if written != result["allocation_table_bytes"]:
                    raise AssertionError((written, result["allocation_table_bytes"]))
        payload["allocation_scenarios"] = scenarios
        payload["allocation_evidence_type"] = "SURROGATE"
        payload["allocation_evidence_note"] = "greedy scalar error model; not end-to-end quality evidence"

    out = outdir / "storage_allocation_analysis.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "minimum_e256_gb": payload["minimum_implemented_uniform_e256_gb_decimal"]}, indent=2))


if __name__ == "__main__":
    main()
