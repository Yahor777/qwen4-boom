#!/usr/bin/env python3
import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

CRF_HALF_LIFE = 128.0
N_CLASS = 8


def f32(x):
    return struct.unpack('<f', struct.pack('<f', float(x)))[0]


class LruSim:
    def __init__(self, n_layer, n_expert, n_slots):
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.empty = n_slots
        self.slot_map = [[n_slots] * n_expert for _ in range(n_layer)]
        self.key_of = [-1] * n_slots
        self.prev = [0] * n_slots
        self.next = [0] * n_slots
        self.list_of = [0] * n_slots
        self.head = [-1] * N_CLASS
        self.tail = [-1] * N_CLASS
        for s in range(n_slots):
            self.prev[s] = s - 1
            self.next[s] = s + 1 if s + 1 < n_slots else -1
        if n_slots:
            self.head[0] = 0
            self.tail[0] = n_slots - 1
        self.crf = [0.0] * (n_layer * n_expert)
        self.last_use = [-1] * (n_layer * n_expert)
        self.clock = [0] * n_layer
        self.n_filled = 0

    def move(self, s, c):
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        if self.prev[s] >= 0:
            self.next[self.prev[s]] = self.next[s]
        else:
            self.head[frm] = self.next[s]
        if self.next[s] >= 0:
            self.prev[self.next[s]] = self.prev[s]
        else:
            self.tail[frm] = self.prev[s]
        self.prev[s] = self.tail[c]
        self.next[s] = -1
        if self.tail[c] >= 0:
            self.next[self.tail[c]] = s
        else:
            self.head[c] = s
        self.tail[c] = s
        self.list_of[s] = c

    def key(self, il, e):
        return il * self.n_expert + e

    def key_layer(self, key):
        return key // self.n_expert

    def key_expert(self, key):
        return key % self.n_expert

    def class_of(self, key):
        return min(N_CLASS - 1, int(math.log2(max(self.crf[key], 1e-30))))

    def decayed_crf(self, il, key):
        age = self.clock[il] - self.last_use[key]
        return f32(f32(self.crf[key]) * f32(2.0 ** (-age / CRF_HALF_LIFE)))

    def use(self, il, key):
        self.crf[key] = f32(self.decayed_crf(il, key) + 1.0)
        self.last_use[key] = self.clock[il]

    def victim(self, il, selected):
        res = -1
        res_score = -1.0
        for c in range(N_CLASS):
            s = self.head[c]
            cand = -1
            while s >= 0:
                key = self.key_of[s]
                if key < 0 or self.key_layer(key) != il or self.key_expert(key) not in selected:
                    cand = s
                    break
                s = self.next[s]
            if cand < 0:
                continue
            key = self.key_of[cand]
            if key < 0:
                return cand
            age = self.clock[self.key_layer(key)] - self.last_use[key]
            score = math.ldexp(float(age), -c)
            if score > res_score:
                res = cand
                res_score = score
        if res < 0:
            raise RuntimeError('no victim')
        return res

    def plan(self, il, ids, n_tokens, n_used):
        selected = set()
        uniq = []
        for e in ids:
            if e not in selected:
                selected.add(e)
                uniq.append(e)
        if len(uniq) > self.n_slots:
            raise RuntimeError('plan does not fit slots')
        slots = self.slot_map[il]
        misses = []
        hits = 0
        for e in uniq:
            key = self.key(il, e)
            self.use(il, key)
            if slots[e] < self.n_slots:
                self.move(slots[e], self.class_of(key))
                hits += 1
            else:
                misses.append(e)
        misses.sort()
        for e in misses:
            s = self.victim(il, selected)
            old = self.key_of[s]
            if old >= 0:
                self.slot_map[self.key_layer(old)][self.key_expert(old)] = self.empty
            else:
                self.n_filled += 1
            key = self.key(il, e)
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))
        self.clock[il] += n_tokens
        return hits, len(misses)


def parse_trace(path):
    b = Path(path).read_bytes()
    if b[:4] != b'MCT1':
        raise ValueError('bad magic')
    pos = 4
    n_layer, n_used, n_group = struct.unpack_from('<III', b, pos)
    pos += 12
    groups = []
    for _ in range(n_group):
        gid, n_expert, n_layers = struct.unpack_from('<III', b, pos)
        pos += 12
        layers = list(struct.unpack_from('<' + 'I' * n_layers, b, pos))
        pos += 4 * n_layers
        split, split_sum = struct.unpack_from('<dd', b, pos)
        pos += 16
        host_bytes, device_host_bytes, alignment = struct.unpack_from('<QQQ', b, pos)
        pos += 24
        nt, = struct.unpack_from('<I', b, pos)
        pos += 4
        tensor_bytes = list(struct.unpack_from('<' + 'Q' * nt, b, pos))
        pos += 8 * nt
        groups.append({'id': gid, 'n_expert': n_expert, 'layers': layers, 'tensor_bytes': tensor_bytes, 'expert_bytes': sum(tensor_bytes), 'host_bytes': host_bytes, 'alignment': alignment})
    records = []
    while pos + 12 <= len(b):
        il, nu, nids = struct.unpack_from('<iii', b, pos)
        pos += 12
        ids = list(struct.unpack_from('<' + 'i' * nids, b, pos))
        pos += 4 * nids
        records.append({'il': il, 'n_used': nu, 'ids': ids, 'width': nids // nu})
    return {'n_layer': n_layer, 'n_used': n_used, 'groups': groups, 'records': records}


def passes_from_records(records):
    passes = []
    cur = []
    for r in records:
        if r['il'] == 0 and cur:
            passes.append(cur)
            cur = []
        cur.append(r)
    if cur:
        passes.append(cur)
    return passes


def width0(p):
    return p[0]['width']


def segment_nospec(passes, prompt_lens, predicted_n):
    # The server emits two width-2 capture/warmup passes before the first request in this harness.
    out = []
    cur = 0
    warmup = min(2, len(passes))
    for pi, width in enumerate(passes[:warmup]):
        out.append({'pass_index': pi, 'role': 'warmup', 'case': None})
    cur = warmup
    for case, prompt_n in prompt_lens:
        rem = prompt_n
        while rem > 0:
            if cur >= len(passes):
                raise RuntimeError('not enough prompt passes')
            w = width0(passes[cur])
            out.append({'pass_index': cur, 'role': 'prompt', 'case': case})
            rem -= w
            cur += 1
        for _ in range(max(0, predicted_n - 1)):
            if cur >= len(passes):
                raise RuntimeError('not enough decode passes')
            out.append({'pass_index': cur, 'role': 'decode', 'case': case})
            cur += 1
    if cur != len(passes):
        raise RuntimeError(f'unassigned passes: {len(passes) - cur}')
    return out


def simulate(trace, n_slots, roles=None):
    groups = trace['groups']
    group_of = {}
    for gi, g in enumerate(groups):
        for il in g['layers']:
            group_of[il] = gi
    sims = [LruSim(trace['n_layer'], g['n_expert'], n_slots) for g in groups]
    records = trace['records']
    passes = passes_from_records(records)
    rec_to_pass = {}
    for pi, p in enumerate(passes):
        for ri, r in enumerate(p):
            rec_to_pass[id(r)] = pi
    totals = defaultdict(lambda: {'hits': 0, 'misses': 0, 'uses': 0, 'bytes': 0, 'records': 0})
    expert_bytes = groups[0]['expert_bytes'] if groups else 0
    for pi, p in enumerate(passes):
        role = roles[pi] if roles else {'role': 'all', 'case': None}
        keys = [('all', None), (role['role'], role.get('case'))]
        for r in p:
            gi = group_of.get(r['il'])
            if gi is None:
                continue
            h, m = sims[gi].plan(r['il'], r['ids'], r['width'], r['n_used'])
            for scope, case in keys:
                kk = scope if case is None else f'{scope}:{case}'
                totals[kk]['hits'] += h
                totals[kk]['misses'] += m
                totals[kk]['uses'] += h + m
                totals[kk]['bytes'] += m * expert_bytes
                totals[kk]['records'] += 1
    return totals, passes


def activation_rows(passes):
    rows = []
    for pi, p in enumerate(passes):
        for r in p:
            ntok = r['width']
            for t in range(ntok):
                rows.append({'pass': pi, 'il': r['il'], 'token_in_pass': t, 'width': ntok, 'experts': set(r['ids'][t*r['n_used']:(t+1)*r['n_used']])})
    return rows


def reuse_analysis(trace, passes, decode_pass_indexes):
    n_used = trace['n_used']
    by_layer = defaultdict(list)
    for pi in decode_pass_indexes:
        for r in passes[pi]:
            if r['width'] == 1:
                by_layer[r['il']].append(set(r['ids']))
    adjacent = []
    reuse_dists = Counter()
    first_dist = Counter()
    for il, seq in by_layer.items():
        for a, b in zip(seq, seq[1:]):
            adjacent.append({'il': il, 'intersection': len(a & b), 'union': len(a | b), 'jaccard': len(a & b) / len(a | b)})
        last = {}
        for i, exps in enumerate(seq):
            for e in exps:
                if e in last:
                    d = i - last[e]
                    if d <= 1: bucket = '1'
                    elif d <= 2: bucket = '2'
                    elif d <= 4: bucket = '3-4'
                    elif d <= 8: bucket = '5-8'
                    elif d <= 16: bucket = '9-16'
                    elif d <= 32: bucket = '17-32'
                    elif d <= 64: bucket = '33-64'
                    else: bucket = '>64'
                    reuse_dists[bucket] += 1
                else:
                    first_dist['first'] += 1
                last[e] = i
    inter = [x['intersection'] for x in adjacent]
    jac = [x['jaccard'] for x in adjacent]
    return {
        'layers_analyzed': len(by_layer),
        'decode_sequences_per_layer': {str(k): len(v) for k, v in sorted(by_layer.items())},
        'adjacent_pairs': len(adjacent),
        'adjacent_intersection_mean_of_8': sum(inter) / len(inter) if inter else None,
        'adjacent_jaccard_mean': sum(jac) / len(jac) if jac else None,
        'adjacent_intersection_histogram': dict(Counter(inter)),
        'reuse_distance_histogram': dict(reuse_dists),
        'first_use_count': first_dist['first'],
    }


def union_analysis(trace, passes, widths=(2, 3, 4)):
    rows = []
    for pi, p in enumerate(passes):
        for r in p:
            if r['width'] not in widths:
                continue
            per_token = []
            union = set()
            for t in range(r['width']):
                s = set(r['ids'][t*r['n_used']:(t+1)*r['n_used']])
                per_token.append(len(s))
                union |= s
            rows.append({'pass': pi, 'il': r['il'], 'width': r['width'], 'sum_unique_per_token': sum(per_token), 'union': len(union), 'ratio': len(union) / sum(per_token)})
    by_width = {}
    for w in widths:
        xs = [r for r in rows if r['width'] == w]
        if xs:
            by_width[str(w)] = {
                'records': len(xs),
                'mean_union_over_sum_unique': sum(r['ratio'] for r in xs) / len(xs),
                'mean_union': sum(r['union'] for r in xs) / len(xs),
                'mean_sum_unique': sum(r['sum_unique_per_token'] for r in xs) / len(xs),
                'union_ratio_histogram': {str(k): v for k, v in sorted(Counter(round(r['ratio'], 3) for r in xs).items())},
            }
    return by_width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--slots', default='396,793,1190,1587,2382,3176,3970')
    ap.add_argument('--prompt-lengths', default='math:17,code:13')
    ap.add_argument('--predicted-n', type=int, default=32)
    ap.add_argument('--no-segment', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args()
    trace = parse_trace(args.trace)
    passes = passes_from_records(trace['records'])
    prompt_lens = []
    for item in args.prompt_lengths.split(','):
        case, n = item.split(':')
        prompt_lens.append((case, int(n)))
    roles = None if args.no_segment else segment_nospec(passes, prompt_lens, args.predicted_n)
    decode_passes = [x['pass_index'] for x in roles if x['role'] == 'decode'] if roles else []
    slot_rows = []
    for s in [int(x) for x in args.slots.split(',')]:
        totals, _ = simulate(trace, s, roles)
        row = {'slots': s}
        for k, v in totals.items():
            row[k] = {**v, 'hit_rate': v['hits'] / v['uses'] if v['uses'] else None}
        slot_rows.append(row)
    out = {
        'schema': 'qwen4boom.moe-cache-trace-analysis.v1',
        'trace': args.trace,
        'n_layer': trace['n_layer'],
        'n_used': trace['n_used'],
        'expert_bytes': trace['groups'][0]['expert_bytes'],
        'pass_count': len(passes),
        'pass_widths_layer0': [width0(p) for p in passes],
        'roles': roles,
        'cache_simulation': slot_rows,
        'reuse': reuse_analysis(trace, passes, decode_passes) if decode_passes else None,
        'multi_position_union': union_analysis(trace, passes),
    }
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end='')

if __name__ == '__main__':
    main()
