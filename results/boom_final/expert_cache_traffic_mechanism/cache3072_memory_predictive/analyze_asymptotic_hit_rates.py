#!/usr/bin/env python3
"""Decode hit-rate time series and frequency-skew analysis for nospec MCT1 traces."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_moe_cache_trace as trace_analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--slots', default='793,1587,2382')
    ap.add_argument('--out')
    args = ap.parse_args()
    trace = trace_analysis.parse_trace(args.trace)
    passes = trace_analysis.passes_from_records(trace['records'])
    roles = trace_analysis.segment_nospec(passes, [('math', 17), ('code', 13)], 32)

    rows = []
    for slots in [int(x) for x in args.slots.split(',')]:
        sim = trace_analysis.LruSim(trace['n_layer'], trace['groups'][0]['n_expert'], slots)
        per_pass = []
        for pi, p in enumerate(passes):
            role = roles[pi]
            hits = misses = 0
            for r in p:
                h, m = sim.plan(r['il'], r['ids'], r['width'], r['n_used'])
                hits += h
                misses += m
            if role['role'] == 'decode':
                per_pass.append({'case': role['case'], 'hits': hits, 'misses': misses, 'hit_rate': hits / (hits + misses)})
        for case in ['math', 'code']:
            rr = [x for x in per_pass if x['case'] == case]
            def agg(xs):
                h = sum(x['hits'] for x in xs)
                m = sum(x['misses'] for x in xs)
                return {'hits': h, 'misses': m, 'hit_rate': h / (h + m)}
            rows.append({
                'slots': slots,
                'case': case,
                'all_decode': agg(rr),
                'first_8_decode_passes': agg(rr[:8]),
                'last_8_decode_passes': agg(rr[-8:]),
                'first_half': agg(rr[:len(rr)//2]),
                'second_half': agg(rr[len(rr)//2:]),
                'per_decode_pass_hit_rate': [x['hit_rate'] for x in rr],
            })

    counts = Counter()
    per_layer = defaultdict(Counter)
    total = 0
    for role in roles:
        if role['role'] != 'decode':
            continue
        for r in passes[role['pass_index']]:
            if r['width'] != 1:
                continue
            for e in set(r['ids']):
                counts[(r['il'], e)] += 1
                per_layer[r['il']][e] += 1
                total += 1
    ordered = sorted(counts.values(), reverse=True)
    static_coverage = {str(n): sum(ordered[:n]) / total for n in [396, 793, 1190, 1587, 2382, 3176]}
    per_layer_coverage = {}
    for k in [8, 16, 32, 64, 128]:
        vals = []
        for c in per_layer.values():
            vals.append(sum(v for _, v in c.most_common(k)) / sum(c.values()))
        per_layer_coverage[str(k)] = sum(vals) / len(vals)


    # Infinite-capacity oracle: process warmup and prompt first, then count only
    # decode first-use misses. This is the compulsory-miss floor for the bounded trace.
    seen = set()
    oracle_cases = {}
    for pi, p in enumerate(passes):
        role = roles[pi]
        for r in p:
            for e in set(r['ids']):
                key = (r['il'], e)
                hit = key in seen
                if not hit:
                    seen.add(key)
                if role['role'] == 'decode':
                    row = oracle_cases.setdefault(role['case'], {'hits': 0, 'misses': 0})
                    row['hits' if hit else 'misses'] += 1
    expert_bytes = trace['groups'][0]['expert_bytes']
    oracle_rows = []
    total_hits = total_misses = 0
    for case in ['math', 'code']:
        row = oracle_cases[case]
        total_hits += row['hits']
        total_misses += row['misses']
        oracle_rows.append({
            'case': case,
            **row,
            'hit_rate': row['hits'] / (row['hits'] + row['misses']),
            'miss_bytes_per_decode_forward': row['misses']*expert_bytes/31,
        })
    oracle_floor = {
        'cases': oracle_rows,
        'combined': {
            'hits': total_hits,
            'misses': total_misses,
            'hit_rate': total_hits/(total_hits + total_misses),
            'miss_bytes': total_misses*expert_bytes,
            'miss_bytes_per_decode_forward': total_misses*expert_bytes/62,
        },
        'note': 'This is a capacity/persistence floor after warmup+prompt for this bounded trace; it does not include speculative prediction or cross-request reuse beyond the two cases.',
    }

    out = {
        'schema': 'qwen4boom.asymptotic-hit-rate-analysis.v1',
        'trace': args.trace,
        'hit_rate_rows': rows,
        'oracle_infinite_cache_decode_floor': oracle_floor,
        'frequency_skew': {
            'decode_uses': total,
            'unique_keys': len(counts),
            'mean_uses_per_active_key': total / len(counts),
            'activation_count_histogram': {str(k): v for k, v in sorted(Counter(counts.values()).items())},
            'same_distribution_static_topn_coverage': static_coverage,
            'per_layer_topk_mean_coverage': per_layer_coverage,
        },
        'notes': [
            'first/second half and first/last-8 rows separate cache warm-up transients from later decode within the bounded 31-decode-pass-per-case trace.',
            'same-distribution static top-N coverage is an oracle reference because it is computed on the same data it is evaluated on; it is not an implementable cross-domain predictor.',
        ],
    }
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
