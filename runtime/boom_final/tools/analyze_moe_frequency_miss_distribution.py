#!/usr/bin/env python3
"""Frequency distribution of ClassLRU cache misses on MCT1 traces."""
import argparse
import collections
import json
import math
import time
from pathlib import Path

from parse_moe_cache_trace import parse
from simulate_moe_cache_policy import class_lru, decode_records

EXPERT_BYTES = 1351680


def analyze(trace_path, capacities_gib=(1, 2, 3, 4)):
    trace = parse(trace_path)
    records, tokens = decode_records(trace)
    if not records:
        raise SystemExit(f'no decode records in {trace_path}')
    n_expert = trace['groups'][0]['n_expert']
    use_counts = collections.Counter()
    for rec in records:
        for e in set(rec['ids']):
            use_counts[(rec['layer'], e)] += 1
    ordered = [key for key, _ in use_counts.most_common()]
    rank = {key: i for i, key in enumerate(ordered)}
    n_pairs = len(ordered)
    total_uses = sum(use_counts.values())
    rows = []
    for gib in capacities_gib:
        capacity = int((gib*1024**3)//EXPERT_BYTES)
        miss_counts = collections.Counter()
        replay = class_lru(records, trace['n_layers'], n_expert, capacity, EXPERT_BYTES, 128.0, miss_counts)
        total_misses = sum(miss_counts.values())
        buckets = []
        for frac in [0.05, 0.1, 0.2, 0.5, 0.8, 1.0]:
            keys = set(ordered[:math.ceil(n_pairs*frac)])
            buckets.append({
                'frequency_top_frac': frac,
                'miss_share': sum(miss_counts[k] for k in keys)/total_misses,
                'use_share': sum(use_counts[k] for k in keys)/total_uses,
            })
        missed_pairs = len(miss_counts)
        rows.append({
            'capacity_gib': gib,
            'slots': capacity,
            'misses': total_misses,
            'hit_rate': replay['hits']/(replay['hits'] + replay['misses']),
            'miss_mb_per_token': total_misses*EXPERT_BYTES/tokens/1e6,
            'mean_normalized_frequency_rank_of_misses': sum(rank[k]*v for k, v in miss_counts.items())/total_misses/n_pairs,
            'missed_pair_count': missed_pairs,
            'single_miss_pair_fraction': sum(1 for v in miss_counts.values() if v == 1)/missed_pairs,
            'top10pct_missed_pairs_share_of_misses': sum(v for _, v in miss_counts.most_common(max(1, int(0.1*missed_pairs))))/total_misses,
            'buckets': buckets,
        })
    return {
        'trace': trace_path,
        'decode_token_estimate': tokens,
        'used_layer_expert_pairs': n_pairs,
        'expert_uses': total_uses,
        'rows': rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = {
        'schema': 'qwen4boom.moe-frequency-miss-distribution.v1',
        'status': 'OFFLINE_CLASSLRU_TRACE_REPLAY_DIAGNOSTIC_NOT_PHYSICAL_IO_OR_QUALITY_PROOF',
        'created_epoch': time.time(),
        'expert_bytes': EXPERT_BYTES,
        'method': 'Expert pairs are ranked by total unique-use frequency within each full trace; ClassLRU128 misses are replayed online from cold cache. Frequency is oracle trace statistics used only to interpret miss composition, not a deployable predictor.',
        'results': [analyze(path) for path in args.traces],
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'output': str(path), 'status': out['status']}, indent=2))


if __name__ == '__main__':
    main()
