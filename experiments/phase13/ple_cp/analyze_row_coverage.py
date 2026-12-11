#!/usr/bin/env python3
"""Coverage/collision audit for original Qwen4 PLE hash heads on the bounded corpus."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from phase13_common import HEADS, OUT, WIDTH, json_dump, load_all, write_csv
from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES, ple_rows_for_tokens


def group_stats(scope: str, split: str, domain: str, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]], cal_buckets: set[int], cal_mixed: set[int], head: int) -> dict:
    row_acc = []
    mixed_vals = []
    bucket_vals = []
    tok_count = 0
    unseen_bucket_acc = 0
    unseen_mixed_acc = 0
    for rows, mixed, tokens in samples:
        col = rows[:, head].astype(np.int64)
        mv = mixed[:, 0 if head < 8 else 1].astype(np.uint64)
        row_acc.append(col)
        mixed_vals.append(mv)
        bucket_vals.append(col - PLE_HEAD_OFFSETS[head])
        tok_count += len(col)
        unseen_bucket_acc += int(np.sum([int(x) not in cal_buckets for x in (col - PLE_HEAD_OFFSETS[head])]))
        unseen_mixed_acc += int(np.sum([int(x) not in cal_mixed for x in mv]))
    rows_flat = np.concatenate(row_acc)
    mixed_flat = np.concatenate(mixed_vals)
    buckets_flat = np.concatenate(bucket_vals)
    unique_rows = np.unique(rows_flat)
    unique_mixed = np.unique(mixed_flat)
    by_bucket = defaultdict(set)
    for m, b in zip(mixed_flat, buckets_flat):
        by_bucket[int(b)].add(int(m))
    multi = sum(1 for s in by_bucket.values() if len(s) > 1)
    collision_accesses = sum(1 for m, b in zip(mixed_flat, buckets_flat) if len(by_bucket[int(b)]) > 1)
    counts = Counter(int(x) for x in rows_flat)
    total_access = len(rows_flat)
    top10 = sum(c for _r, c in counts.most_common(max(1, min(len(counts), 10))))
    top1pct = sum(c for _r, c in counts.most_common(max(1, int(np.ceil(len(counts) * 0.01)))))
    return {
        "scope": scope,
        "split": split,
        "domain": domain,
        "head": head,
        "head_kind": "bigram" if head < 8 else "trigram",
        "positions": tok_count,
        "row_accesses": total_access,
        "unique_rows": len(unique_rows),
        "unique_buckets": len(np.unique(buckets_flat)),
        "unique_mixed_hashes": len(unique_mixed),
        "mean_distinct_mixed_per_occupied_bucket": float(len(unique_mixed) / max(1, len(np.unique(buckets_flat)))),
        "occupied_buckets_with_multiple_mixed": multi,
        "occupied_bucket_multi_mixed_fraction": float(multi / max(1, len(by_bucket))),
        "accesses_in_collisioned_bucket_fraction": float(collision_accesses / max(1, total_access)),
        "unseen_bucket_access_fraction_vs_calibration": float(unseen_bucket_acc / max(1, total_access)),
        "unseen_mixed_access_fraction_vs_calibration": float(unseen_mixed_acc / max(1, total_access)),
        "top10_row_access_coverage": float(top10 / max(1, total_access)),
        "top1pct_unique_row_access_coverage": float(top1pct / max(1, total_access)),
    }


def main() -> None:
    rows, seqs, _weights, _grams = load_all()
    prepared = {}
    cal_buckets = {h: set() for h in range(HEADS)}
    cal_mixed = {h: set() for h in range(HEADS)}
    for s in seqs:
        calc_rows, mixed = ple_rows_for_tokens([int(x) for x in s["tokens"]])
        if not np.array_equal(calc_rows, s["rows"]):
            raise AssertionError(f"teacher row ids do not match exact hash lookup for sequence {s['index']}")
        prepared[s["index"]] = (s["rows"], mixed, s["tokens"])
        if s["split"] == "calibration":
            for h in range(HEADS):
                cal_buckets[h].update((s["rows"][:, h] - PLE_HEAD_OFFSETS[h]).astype(int).tolist())
                cal_mixed[h].update(mixed[:, 0 if h < 8 else 1].astype(int).tolist())

    out = []
    for h in range(HEADS):
        for s in seqs:
            out.append(group_stats("sequence", s["split"], s["domain"], [prepared[s["index"]]], cal_buckets[h], cal_mixed[h], h))
        for split in ("calibration", "validation"):
            samples = [prepared[s["index"]] for s in seqs if s["split"] == split]
            out.append(group_stats("split", split, "ALL", samples, cal_buckets[h], cal_mixed[h], h))
        for domain in sorted({s["domain"] for s in seqs}):
            samples = [prepared[s["index"]] for s in seqs if s["domain"] == domain]
            split = "+".join(sorted({s["split"] for s in seqs if s["domain"] == domain}))
            out.append(group_stats("domain", split, domain, samples, cal_buckets[h], cal_mixed[h], h))

    write_csv(OUT / "ROW_COVERAGE.csv", out)
    json_dump(OUT / "ROW_COVERAGE_AUDIT.json", {
        "method": "exact original Qwen4 PLE hash reconstruction; teacher row ids verified bit-exactly before auditing",
        "row_width": WIDTH,
        "heads": HEADS,
        "head_vocab_sizes": [int(x) for x in PLE_HEAD_VOCAB_SIZES],
        "hash_collision_semantics": "distinct pre-modulo mixed ngram hashes may share a bucket; numeric bucket index is not treated as semantic and no rehashing is performed",
        "rows": len(out),
        "teacher_lookup_mismatches": 0,
    })
    print(json.dumps({"event": "phase13_row_coverage", "rows": len(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
