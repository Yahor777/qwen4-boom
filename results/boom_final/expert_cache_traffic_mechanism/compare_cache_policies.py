#!/usr/bin/env python3
"""Offline cache-policy comparison for MCT1 streamed-expert traces.

This is diagnostic only. Belady/MIN uses future knowledge, so it is an upper
bound, not an implementable runtime policy.
"""
import argparse
import json
import sys
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_moe_cache_trace as trace_analysis


def build_events(trace, passes, roles):
    decode_set = {x['pass_index'] for x in roles if x['role'] == 'decode'} if roles else set()
    events = []
    for pi, p in enumerate(passes):
        for r in p:
            seen = set()
            for expert in r['ids']:
                key = (r['il'], expert)
                if key in seen:
                    continue
                seen.add(key)
                events.append((key, pi in decode_set))
    return events


def simulate_lru(events, capacity):
    cache = OrderedDict()
    hits = misses = 0
    for key, measured in events:
        hit = key in cache
        if hit:
            cache.move_to_end(key)
        else:
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[key] = None
        if measured:
            hits += int(hit)
            misses += int(not hit)
    return {'hits': hits, 'misses': misses, 'hit_rate': hits / (hits + misses) if hits + misses else None}


def simulate_belady(events, capacity):
    occurrences = {}
    for i, (key, _) in enumerate(events):
        occurrences.setdefault(key, []).append(i)

    def next_after(key, i):
        arr = occurrences[key]
        j = bisect_right(arr, i)
        return arr[j] if j < len(arr) else 10**12

    cache = set()
    hits = misses = 0
    for i, (key, measured) in enumerate(events):
        hit = key in cache
        if not hit:
            if len(cache) >= capacity:
                victim = max(cache, key=lambda x: next_after(x, i))
                cache.remove(victim)
            cache.add(key)
        if measured:
            hits += int(hit)
            misses += int(not hit)
    return {'hits': hits, 'misses': misses, 'hit_rate': hits / (hits + misses) if hits + misses else None}


def decode_totals(totals):
    h = totals['decode:math']['hits'] + totals['decode:code']['hits']
    m = totals['decode:math']['misses'] + totals['decode:code']['misses']
    return {'hits': h, 'misses': m, 'hit_rate': h / (h + m) if h + m else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--slots', default='396,793,1190,1587,2382,3176')
    ap.add_argument('--prompt-lengths', default='math:17,code:13')
    ap.add_argument('--predicted-n', type=int, default=32)
    ap.add_argument('--out')
    args = ap.parse_args()

    trace = trace_analysis.parse_trace(args.trace)
    passes = trace_analysis.passes_from_records(trace['records'])
    prompt_lens = []
    for item in args.prompt_lengths.split(','):
        case, n = item.split(':')
        prompt_lens.append((case, int(n)))
    roles = trace_analysis.segment_nospec(passes, prompt_lens, args.predicted_n)
    events = build_events(trace, passes, roles)
    rows = []
    for slots in [int(x) for x in args.slots.split(',')]:
        totals, _ = trace_analysis.simulate(trace, slots, roles)
        rows.append({
            'slots': slots,
            'runtime_crf_lru_decode': decode_totals(totals),
            'global_lru_decode': simulate_lru(events, slots),
            'belady_upper_bound_decode': simulate_belady(events, slots),
        })

    original_half_life = trace_analysis.CRF_HALF_LIFE
    half_life_rows = []
    for half_life in [16, 32, 64, 128, 256, 512, 1024, 1000000]:
        trace_analysis.CRF_HALF_LIFE = half_life
        totals, _ = trace_analysis.simulate(trace, 793, roles)
        half_life_rows.append({'half_life': half_life, 'slots': 793, 'runtime_crf_lru_decode': decode_totals(totals)})
    trace_analysis.CRF_HALF_LIFE = original_half_life

    out = {
        'schema': 'qwen4boom.moe-cache-policy-comparison.v1',
        'trace': args.trace,
        'event_count': len(events),
        'decode_uses': sum(1 for _, measured in events if measured),
        'unique_keys_all': len({key for key, _ in events}),
        'capacity_rows': rows,
        'crf_half_life_sweep_slots793': half_life_rows,
        'limitations': [
            'Belady/MIN uses future knowledge and is an offline upper bound, not an implementable policy.',
            'Events include warmup and prompt processing to reproduce cache state; only decode events are counted in hit/miss metrics.',
            'The comparison treats unique expert keys independently and does not model simultaneous same-layer plan protection exactly.',
        ],
    }
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
