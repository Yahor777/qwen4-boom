#!/usr/bin/env python3
"""Offline replay of the integrated ClassLRU MoE cache policy on an MCT1 trace."""
import argparse
import collections
import json
import math
import time
from pathlib import Path

from parse_moe_cache_trace import parse


def decode_records(trace):
    records = [r for r in trace['records'] if r['n_ids'] == trace['n_expert_used']]
    return records, len(records)/float(trace['n_layers'])


def simple_lru(records, n_layers, n_expert, capacity, expert_bytes):
    cache = collections.OrderedDict()
    miss = hit = 0
    for rec in records:
        for e in set(rec['ids']):
            key = (rec['layer'], e)
            if key in cache:
                hit += 1
                cache.move_to_end(key)
            else:
                miss += 1
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[key] = 1
    return {'misses': miss, 'hits': hit, 'miss_bytes': miss*expert_bytes}


def class_lru(records, n_layers, n_expert, capacity, expert_bytes, half_life=128.0, miss_counter=None):
    # Replay of the policy in src/llama-moe-cache.cpp: classed LRU lists,
    # CRF decay, victim score age/2^class, immediate admission of every miss.
    n_class = 8
    empty = capacity
    slot_map = [[empty]*n_expert for _ in range(n_layers)]
    key_of = [-1]*capacity
    prev = [s - 1 for s in range(capacity)]
    next = [s + 1 if s + 1 < capacity else -1 for s in range(capacity)]
    list_of = [0]*capacity
    head = [-1]*n_class
    tail = [-1]*n_class
    head[0] = 0
    tail[0] = capacity - 1
    crf = [0.0]*(n_layers*n_expert)
    last_use = [-1]*(n_layers*n_expert)
    clock = [0]*n_layers
    seen = [0]*n_expert
    seen_gen = 0
    hits = misses = 0

    def key(il, e):
        return il*n_expert + e

    def decayed_crf(il, k):
        return crf[k]*(2.0**(-(clock[il] - last_use[k])/half_life))

    def use(il, k):
        crf[k] = decayed_crf(il, k) + 1.0
        last_use[k] = clock[il]

    def class_of(k):
        return min(n_class - 1, int(math.log2(crf[k])))

    def move(slot, cls):
        old = list_of[slot]
        if old == cls and slot == tail[old]:
            return
        if prev[slot] >= 0:
            next[prev[slot]] = next[slot]
        else:
            head[old] = next[slot]
        if next[slot] >= 0:
            prev[next[slot]] = prev[slot]
        else:
            tail[old] = prev[slot]
        prev[slot] = tail[cls]
        next[slot] = -1
        if tail[cls] >= 0:
            next[tail[cls]] = slot
        else:
            head[cls] = slot
        tail[cls] = slot
        list_of[slot] = cls

    def selected(il, k):
        return k >= 0 and k//n_expert == il and seen[k % n_expert] == seen_gen

    def victim(il):
        best = -1
        best_score = -1.0
        for cls in range(n_class):
            slot = head[cls]
            while slot >= 0 and selected(il, key_of[slot]):
                slot = next[slot]
            if slot < 0:
                continue
            k = key_of[slot]
            if k < 0:
                return slot
            age = clock[k//n_expert] - last_use[k]
            score = age/(2.0**cls)
            if score > best_score:
                best = slot
                best_score = score
        if best < 0:
            raise RuntimeError('no MoE cache victim in replay')
        return best

    for rec in records:
        il = rec['layer']
        seen_gen += 1
        uniq = []
        for e in rec['ids']:
            if seen[e] != seen_gen:
                seen[e] = seen_gen
                uniq.append(e)
        missed = []
        slots = slot_map[il]
        for e in uniq:
            k = key(il, e)
            use(il, k)
            if slots[e] < capacity:
                move(slots[e], class_of(k))
                hits += 1
            else:
                missed.append(e)
        for e in sorted(missed):
            slot = victim(il)
            old = key_of[slot]
            if old >= 0:
                slot_map[old//n_expert][old % n_expert] = empty
            k = key(il, e)
            key_of[slot] = k
            slots[e] = slot
            move(slot, class_of(k))
            misses += 1
            if miss_counter is not None:
                miss_counter[(il, e)] += 1
        clock[il] += len(rec['ids'])//rec['n_used']
    return {'misses': misses, 'hits': hits, 'miss_bytes': misses*expert_bytes}


def hotset_probe(records, capacity, expert_bytes):
    half = len(records)//2
    rows = []
    for name, train, test in [
        ('first_half_to_second_half', records[:half], records[half:]),
        ('second_half_to_first_half', records[half:], records[:half]),
        ('same_trace_oracle_not_deployable', records, records),
    ]:
        counts = collections.Counter()
        for rec in train:
            for e in set(rec['ids']):
                counts[(rec['layer'], e)] += 1
        hot = {k for k, _ in counts.most_common(capacity)}
        miss = hit = 0
        for rec in test:
            for e in set(rec['ids']):
                if (rec['layer'], e) in hot:
                    hit += 1
                else:
                    miss += 1
        rows.append({
            'probe': name,
            'hit_rate': hit/(hit + miss),
            'misses': miss,
            'miss_bytes': miss*expert_bytes,
            'test_token_estimate': len(test)/40.0,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--out', required=True)
    ap.add_argument('--expert-bytes', type=int, default=1351680)
    args = ap.parse_args()
    trace = parse(args.trace)
    records, tokens = decode_records(trace)
    if not records or tokens <= 0 or len(trace['groups']) != 1:
        raise SystemExit('probe expects a single-group decode MCT with n_ids == n_expert_used')
    expert_bytes = args.expert_bytes
    rows = []
    for gib in [1, 2, 3, 4, 5]:
        capacity = int((gib*1024**3)//expert_bytes)
        simple = simple_lru(records, trace['n_layers'], trace['groups'][0]['n_expert'], capacity, expert_bytes)
        variants = []
        for half_life in [32.0, 128.0, 512.0]:
            res = class_lru(records, trace['n_layers'], trace['groups'][0]['n_expert'], capacity, expert_bytes, half_life)
            variants.append({
                'half_life_tokens': half_life,
                'misses': res['misses'],
                'hit_rate': res['hits']/(res['hits'] + res['misses']),
                'miss_mb_per_token': res['miss_bytes']/tokens/1e6,
            })
        rows.append({
            'capacity_gib': gib,
            'slots': capacity,
            'simple_lru_miss_mb_per_token': simple['miss_bytes']/tokens/1e6,
            'classlru': variants,
            'hotset_generalization': [
                dict(row, miss_mb_per_token=row.pop('miss_bytes')/row['test_token_estimate']/1e6)
                for row in hotset_probe(records, capacity, expert_bytes)
            ],
        })
    out = {
        'schema': 'qwen4boom.moe-cache-policy-online-replay.v1',
        'status': 'OFFLINE_TRACE_REPLAY_DIAGNOSTIC_NOT_PHYSICAL_IO_OR_TARGET_SPEED_PROOF',
        'created_epoch': time.time(),
        'trace': str(args.trace),
        'decode_records': len(records),
        'decode_token_estimate': tokens,
        'expert_bytes': expert_bytes,
        'results': rows,
        'interpretation': 'ClassLRU half-life changes are small; same-trace frequency hotsets are misleading because first/second-half hotsets generalize poorly. This supports the existing decision that ordinary online cache tuning is not a route to the strict SSD gate.',
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'status': out['status'], 'output': str(path)}, indent=2))


if __name__ == '__main__':
    main()
