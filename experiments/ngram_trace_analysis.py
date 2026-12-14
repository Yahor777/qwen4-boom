#!/usr/bin/env python3
"""Trace exact Qwen4 PLE n-gram row lookups on disjoint Phase 2 text splits.

The hash logic mirrors llama.cpp src/models/qwen4exp.cpp as of commit 8b8662c:
uint64 multiplications wrap modulo 2^64, bigram heads are 0..7 and trigram
heads are 8..15.  Missing predecessors and positions cut by the PLE padding
token use token 248044.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261207
MASK64 = (1 << 64) - 1

# GGUF metadata in the IQ3_XXS/ISTA file, also present in the official GGUF.
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_EOS_TOKEN_ID = 248044
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
PLE_HEAD_OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]
PLE_HEAD_VOCAB_SIZES = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]
ROW_BYTES = 128 * 2
PAGE_SIZE = 4096
ROWS_PER_PAGE = PAGE_SIZE // ROW_BYTES


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ple_rows_for_tokens(tokens: list[int], eos: int = PLE_EOS_TOKEN_ID) -> tuple[np.ndarray, np.ndarray]:
    """Return int64 row ids [n_tokens,16] and mixed hashes [n_tokens,2]."""
    rows = np.empty((len(tokens), 16), dtype=np.int64)
    mixed_out = np.empty((len(tokens), 2), dtype=np.uint64)
    for i, tok in enumerate(tokens):
        ctx = [tok, eos, eos]
        cut = False
        for s in (1, 2):
            pos = i - s
            pred = tokens[pos] if pos >= 0 else -1
            cut = cut or pred < 0 or pred == eos
            ctx[s] = eos if cut else pred
        for n in (2, 3):
            mixed = (ctx[0] * PLE_MULTIPLIERS[0]) & MASK64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULTIPLIERS[j]) & MASK64
            base = (n - 2) * PLE_HEADS_PER_NGRAM
            mixed_out[i, n - 2] = mixed
            for g in range(PLE_HEADS_PER_NGRAM):
                h = base + g
                rows[i, h] = int(mixed % PLE_HEAD_VOCAB_SIZES[h]) + PLE_HEAD_OFFSETS[h]
    return rows, mixed_out


def lru_hit_rate(accesses: np.ndarray, capacity: int) -> float:
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    for row in accesses:
        r = int(row)
        if r in cache:
            hits += 1
            cache.move_to_end(r)
        else:
            cache[r] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits / len(accesses)


def reuse_distance_stats(accesses: np.ndarray) -> dict[str, float]:
    last: dict[int, int] = {}
    distances = []
    for i, row in enumerate(accesses):
        r = int(row)
        if r in last:
            distances.append(i - last[r])
        last[r] = i
    if not distances:
        return {"repeat_fraction": 0.0}
    arr = np.array(distances, dtype=np.float64)
    return {
        "repeat_fraction": len(distances) / len(accesses),
        "reuse_distance_p50": float(np.percentile(arr, 50)),
        "reuse_distance_p90": float(np.percentile(arr, 90)),
        "reuse_distance_p99": float(np.percentile(arr, 99)),
        "reuse_distance_mean": float(arr.mean()),
    }


def coverage_by_top_rows(counts: Counter[int], total_accesses: int) -> list[dict[str, float]]:
    total_unique = max(1, len(counts))
    out = []
    for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
        k = max(1, int(total_unique * frac))
        covered = sum(c for _, c in counts.most_common(k))
        out.append({
            "top_unique_fraction": frac,
            "top_unique_rows": k,
            "covered_access_fraction": covered / total_accesses,
        })
    return out


def split_stats(name: str, path: Path, tokenizer: Tokenizer) -> dict:
    text = path.read_text(encoding="utf-8")
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    rows, mixed = ple_rows_for_tokens(tokens)
    flat = rows.reshape(-1)
    counts = Counter(int(x) for x in flat)
    unique_rows = len(counts)
    total = len(flat)
    count_arr = np.array(list(counts.values()), dtype=np.float64)
    probs = count_arr / count_arr.sum()
    row_entropy = float(-np.sum(probs * np.log2(probs)))

    # Hash collision statistics are measured per head over distinct raw n-gram/mixed-hash values.
    collision = []
    for kind, cols in [("bigram", range(0, 8)), ("trigram", range(8, 16))]:
        mixed_col = mixed[:, 0 if kind == "bigram" else 1]
        for h in cols:
            vocab = PLE_HEAD_VOCAB_SIZES[h]
            local_rows = rows[:, h]
            # A mixed value is the pre-modulo hash input.  Group membership is approximated by
            # equality of the uint64 mixed value, which is exact unless two different n-grams collide before modulo.
            pairs = {}
            for m, r in zip(mixed_col, local_rows):
                pairs.setdefault(int(m), int(r))
            distinct_mixed = len(pairs)
            distinct_rows = len(set(int(x) for x in local_rows))
            expected_occupied = vocab * (1 - np.exp(-distinct_mixed / vocab))
            collision.append({
                "kind": kind,
                "head": h,
                "positions": len(tokens),
                "distinct_mixed_values": distinct_mixed,
                "distinct_rows_touched": distinct_rows,
                "mean_positions_per_touched_row": len(tokens) / max(1, distinct_rows),
                "expected_occupied_rows_random_ballot": float(expected_occupied),
                "touched_over_expected_random": distinct_rows / max(1e-12, expected_occupied),
            })

    lru = []
    for rows_capacity in [256, 1024, 4096, 16384, 65536, 262144]:
        lru.append({
            "row_capacity": rows_capacity,
            "bytes_capacity": rows_capacity * ROW_BYTES,
            "hit_rate": lru_hit_rate(flat, rows_capacity),
        })

    top = counts.most_common(32)
    result = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "tokens": len(tokens),
        "lookup_accesses": total,
        "unique_rows_touched": unique_rows,
        "unique_row_fraction_of_table": unique_rows / 160003584,
        "mean_accesses_per_touched_row": total / unique_rows,
        "row_count_entropy_bits": row_entropy,
        "row_count_entropy_uniform_bits": float(np.log2(unique_rows)),
        "count_percentiles": {
            "p50": float(np.percentile(count_arr, 50)),
            "p90": float(np.percentile(count_arr, 90)),
            "p99": float(np.percentile(count_arr, 99)),
            "max": float(count_arr.max()),
        },
        "coverage_by_top_rows": coverage_by_top_rows(counts, total),
        "reuse": reuse_distance_stats(flat),
        "lru_row_cache": lru,
        "collision_by_head": collision,
        "top_rows": [{"row": int(r), "count": int(c), "access_share": c / total} for r, c in top],
    }
    return result, rows, tokens


def overlap_stats(rows_by_split: dict[str, np.ndarray]) -> dict:
    sets = {k: set(int(x) for x in v.reshape(-1)) for k, v in rows_by_split.items()}
    out = {}
    for a in sets:
        out[a] = {}
        for b in sets:
            if a == b:
                continue
            inter = len(sets[a] & sets[b])
            out[a][b] = {
                "shared_unique_rows": inter,
                "shared_fraction_of_a": inter / max(1, len(sets[a])),
                "shared_fraction_of_b": inter / max(1, len(sets[b])),
            }
    return out


def measure_rows(gguf_path: Path, row_ids: Iterable[int], sample_limit: int = 4096) -> dict:
    import sys
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader

    selected = sorted(set(int(x) for x in row_ids))[:sample_limit]
    reader = GGUFReader(str(gguf_path))
    tensor = reader.tensors[0]
    raw = tensor.data[selected]
    u16 = raw.view(np.uint16).reshape(len(selected), 128)
    vals = (u16.astype(np.uint32) << 16).view(np.float32)
    norms = np.linalg.norm(vals, axis=1)
    return {
        "sampled_rows": len(selected),
        "row_bytes": ROW_BYTES,
        "norm_mean": float(norms.mean()),
        "norm_p50": float(np.percentile(norms, 50)),
        "norm_p90": float(np.percentile(norms, 90)),
        "norm_max": float(norms.max()),
        "zero_component_fraction": float(np.mean(vals == 0.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    ap.add_argument("--gguf", default="/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2" / "ngram_trace.json"))
    args = ap.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    rows_by_split: dict[str, np.ndarray] = {}
    split_results = {}
    tokens_by_split = {}
    for name in ["calibration", "validation", "heldout"]:
        res, rows, tokens = split_stats(name, ROOT / "data" / "phase2" / f"{name}.txt", tokenizer)
        split_results[name] = res
        rows_by_split[name] = rows
        tokens_by_split[name] = tokens

    top_rows = [x["row"] for x in split_results["calibration"]["top_rows"]]
    row_measurement = None
    if Path(args.gguf).exists():
        row_measurement = measure_rows(Path(args.gguf), top_rows)

    out = {
        "method": "exact static PLE hash trace; no model inference or quality claim",
        "source_reference": "llama.cpp src/models/qwen4exp.cpp commit 8b8662c, llm_graph_input_qwen4exp_ple::set_input",
        "constants": {
            "ngram_size": PLE_NGRAM_SIZE,
            "heads_per_ngram": PLE_HEADS_PER_NGRAM,
            "heads_total": 16,
            "row_width_elements": 128,
            "row_bytes_bf16": ROW_BYTES,
            "rows_per_4kib_page": ROWS_PER_PAGE,
            "ple_padding_token": PLE_EOS_TOKEN_ID,
            "multipliers": PLE_MULTIPLIERS,
            "head_offsets": PLE_HEAD_OFFSETS,
            "head_vocab_sizes": PLE_HEAD_VOCAB_SIZES,
        },
        "splits": split_results,
        "unique_row_overlap": overlap_stats(rows_by_split),
        "top_calibration_row_measurement": row_measurement,
        "interpretation_limits": [
            "frequency is not proof of functional importance",
            "the trace uses continuous plain text without chat-template control tokens",
            "English WikiText is not a complete proxy for multilingual or coding traffic",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "tokens": {k: v["tokens"] for k, v in split_results.items()},
        "unique_rows": {k: v["unique_rows_touched"] for k, v in split_results.items()},
        "lru_4096_hit": {k: [x for x in v["lru_row_cache"] if x["row_capacity"] == 4096][0]["hit_rate"] for k, v in split_results.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
