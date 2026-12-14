#!/usr/bin/env python3
"""Segmented online MoE cache replay: separates cold-start warmup from steady-state locality."""
import argparse
import json
import time
from pathlib import Path

from parse_moe_cache_trace import parse
from simulate_moe_cache_policy import class_lru, decode_records, simple_lru


def segmented(records, n_layers, n_expert, capacity, expert_bytes, policy, window_tokens=32):
    step = n_layers*window_tokens
    rows = []
    prev_hits = prev_misses = 0
    prev_end = 0
    for end in range(step, len(records) + step, step):
        end = min(end, len(records))
        if policy == 'classlru':
            res = class_lru(records[:end], n_layers, n_expert, capacity, expert_bytes, 128.0)
        else:
            res = simple_lru(records[:end], n_layers, n_expert, capacity, expert_bytes)
        hits = res['hits'] - prev_hits
        misses = res['misses'] - prev_misses
        nrec = end - prev_end
        tokens = nrec/float(n_layers)
        rows.append({
            'end_record': end,
            'start_token': (end - nrec)/float(n_layers),
            'tokens': tokens,
            'hits': hits,
            'misses': misses,
            'hit_rate': hits/(hits + misses) if hits + misses else None,
            'miss_mb_per_token': misses*expert_bytes/tokens/1e6 if tokens else None,
        })
        prev_hits = res['hits']
        prev_misses = res['misses']
        prev_end = end
        if end == len(records):
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--expert-bytes', type=int, default=1351680)
    args = ap.parse_args()
    all_rows = []
    for trace_path in args.traces:
        trace = parse(trace_path)
        records, tokens = decode_records(trace)
        if not records:
            raise SystemExit(f'no decode records in {trace_path}')
        n_expert = trace['groups'][0]['n_expert']
        for gib in [1, 2, 3, 4, 5]:
            capacity = int((gib*1024**3)//args.expert_bytes)
            row = {
                'capacity_gib': gib,
                'slots': capacity,
                'simple_lru_windows': segmented(records, trace['n_layers'], n_expert, capacity, args.expert_bytes, 'simple'),
                'classlru128_windows': segmented(records, trace['n_layers'], n_expert, capacity, args.expert_bytes, 'classlru'),
            }
            all_rows.append({
                'trace': trace_path,
                'trace_name': Path(trace_path).name,
                'decode_token_estimate': tokens,
                'capacity_gib': gib,
                'slots': capacity,
                'simple_lru_windows': row['simple_lru_windows'],
                'classlru128_windows': row['classlru128_windows'],
            })
    out = {
        'schema': 'qwen4boom.moe-cache-steady-state-replay.v1',
        'status': 'OFFLINE_TRACE_REPLAY_DIAGNOSTIC_NOT_PHYSICAL_IO_OR_TARGET_SPEED_PROOF',
        'created_epoch': time.time(),
        'expert_bytes': args.expert_bytes,
        'window_tokens': 32,
        'method': 'class_lru/simple_lru are run cumulatively from a cold cache on trace prefixes; per-window hits/misses are differences of cumulative counts, so later windows retain earlier cache state. First windows are warmup-dominated. T4 routing traces are not RX570 target evidence; rx570 long trace is target-generated but still offline routing evidence only.',
        'results': all_rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'status': out['status'], 'output': str(path)}, indent=2))


if __name__ == '__main__':
    main()
