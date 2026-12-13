#!/usr/bin/env python3
"""Replay analysis for implementable predictive expert-cache policies."""
import argparse
import json
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_moe_cache_trace as trace_analysis


def load_decode_sequences(trace_path):
    trace = trace_analysis.parse_trace(trace_path)
    passes = trace_analysis.passes_from_records(trace['records'])
    roles = trace_analysis.segment_nospec(passes, [('math', 17), ('code', 13)], 32)
    seq = {'math': defaultdict(list), 'code': defaultdict(list)}
    flat = {}
    for role in roles:
        if role['role'] != 'decode':
            continue
        for r in passes[role['pass_index']]:
            if r['width'] != 1:
                continue
            experts = set(r['ids'])
            seq[role['case']][r['il']].append(experts)
            flat.setdefault(role['case'], []).extend((r['il'], e) for e in experts)
    return trace, passes, roles, seq, flat


def fit_transitions(train):
    trans = defaultdict(Counter)
    marg = defaultdict(Counter)
    for il, values in train.items():
        marg[il].update(e for s in values for e in s)
        for a, b in zip(values, values[1:]):
            for i in a:
                for j in b:
                    trans[(il, i)][j] += 1
    return trans, marg


def eval_transition(train, test, mode='cond', persistence_weight=0.0):
    trans, marg = fit_transitions(train)
    vals = []
    for il, values in test.items():
        for a, b in zip(values, values[1:]):
            score = Counter()
            if mode in ('cond', 'both'):
                for i in a:
                    total = sum(trans[(il, i)].values()) or 1
                    for j, count in trans[(il, i)].items():
                        score[j] += count / total
            if mode in ('persist', 'both'):
                for j in a:
                    score[j] += persistence_weight
            if mode == 'marginal':
                score.update(dict(marg[il]))
            pred = {x for x, _ in score.most_common(8)}
            vals.append(len(pred & b))
    return {
        'mean_overlap_of_8': sum(vals) / len(vals) if vals else None,
        'histogram': {str(k): v for k, v in sorted(Counter(vals).items())},
        'pairs': len(vals),
    }


def split_layers(seq, fractions):
    out = []
    for start, end in fractions:
        out.append({il: v[int(len(v)*start):int(len(v)*end)] for il, v in seq.items()})
    return out


def evaluate_transition_predictors(seq):
    rows = []
    for train_case, test_case in [('math', 'code'), ('code', 'math')]:
        row = {'split': f'{train_case}->test-{test_case}'}
        for mode, w in [('persistence', 1.0), ('marginal', 0.0), ('conditional', 0.0), ('conditional+persistence-w0.25', 0.25), ('conditional+persistence-w0.5', 0.5)]:
            if mode == 'persistence':
                res = eval_transition(seq[train_case], seq[test_case], 'persist', 1.0)
            elif mode == 'marginal':
                res = eval_transition(seq[train_case], seq[test_case], 'marginal')
            elif mode == 'conditional':
                res = eval_transition(seq[train_case], seq[test_case], 'cond')
            else:
                res = eval_transition(seq[train_case], seq[test_case], 'both', w)
            row[mode] = res
        rows.append(row)

    holdout_rows = []
    for case in ['math', 'code']:
        train, val, test = split_layers(seq[case], [(0.0, 0.5), (0.5, 0.75), (0.75, 1.0)])
        weights = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
        val_rows = []
        for w in weights:
            res = eval_transition(train, val, 'both', w)
            val_rows.append({'persistence_weight': w, 'val_mean_overlap_of_8': res['mean_overlap_of_8'], 'val_pairs': res['pairs']})
        best = max(val_rows, key=lambda x: x['val_mean_overlap_of_8'])
        test_res = eval_transition(train, test, 'both', best['persistence_weight'])
        persist_test = eval_transition(train, test, 'persist', 1.0)
        holdout_rows.append({
            'case': case,
            'split': 'first-50pct-train/next-25pct-val/final-25pct-test per layer',
            'validation': val_rows,
            'selected_persistence_weight': best['persistence_weight'],
            'test_mean_overlap_of_8': test_res['mean_overlap_of_8'],
            'test_pairs': test_res['pairs'],
            'persistence_only_test_mean_overlap_of_8': persist_test['mean_overlap_of_8'],
        })
    return {'cross_domain': rows, 'within_case_holdout': holdout_rows}


def evaluate_static_frequency(flat):
    rows = []
    for train_case, test_case in [('math', 'code'), ('code', 'math')]:
        counts = Counter(flat[train_case])
        order = [k for k, _ in counts.most_common()]
        caps = {}
        for n in [396, 793, 1587, 2382, 3176]:
            hot = set(order[:n])
            hits = sum(1 for k in flat[test_case] if k in hot)
            misses = len(flat[test_case]) - hits
            caps[str(n)] = {'hits': hits, 'misses': misses, 'hit_rate': hits / (hits + misses)}
        rows.append({'train': train_case, 'test': test_case, 'capacity_rows': caps})
    return rows


def oracle_static_frequency(flat):
    counts = Counter(flat['math'] + flat['code'])
    total = sum(counts.values())
    ordered = sorted(counts.values(), reverse=True)
    return {str(n): {'coverage': sum(ordered[:n]) / total, 'keys': min(n, len(ordered))} for n in [396, 793, 1190, 1587, 2382, 3176]}


def frequency_skew(flat):
    counts = Counter(flat['math'] + flat['code'])
    return {
        'decode_uses': sum(counts.values()),
        'unique_keys': len(counts),
        'mean_uses_per_active_key': sum(counts.values()) / len(counts),
        'activation_count_histogram': {str(k): v for k, v in sorted(Counter(counts.values()).items())},
        'max_activations_for_one_key': max(counts.values()),
    }


def build_events_with_passes(trace, passes, roles):
    decode_set = {x['pass_index'] for x in roles if x['role'] == 'decode'}
    events = []
    pass_keys = defaultdict(list)
    for pi, p in enumerate(passes):
        for r in p:
            seen = set()
            for expert in r['ids']:
                key = (r['il'], expert)
                if key in seen:
                    continue
                seen.add(key)
                events.append((key, pi, pi in decode_set))
                pass_keys[pi].append(key)
    return events, pass_keys


def sim_pin_lru(events, pass_keys, capacity, mode):
    cache = OrderedDict()
    hits = misses = 0
    cur_pass = -1
    protected = set()
    for key, pi, measured in events:
        if pi != cur_pass:
            cur_pass = pi
            protected = set(pass_keys.get(pi - 1, [])) if mode in ('prev', 'curprev') else set()
        if mode == 'curprev':
            protected.add(key)
        hit = key in cache
        if hit:
            cache.move_to_end(key)
        else:
            if len(cache) >= capacity:
                victim = None
                for candidate in cache.keys():
                    if candidate not in protected:
                        victim = candidate
                        break
                if victim is None:
                    victim = next(iter(cache))
                del cache[victim]
            cache[key] = None
        if measured:
            hits += int(hit)
            misses += int(not hit)
    return {'hits': hits, 'misses': misses, 'hit_rate': hits / (hits + misses)}


def evaluate_previous_pass_pinning(trace, passes, roles):
    events, pass_keys = build_events_with_passes(trace, passes, roles)
    rows = []
    for cap in [396, 793, 1587, 2382]:
        rows.append({
            'slots': cap,
            'lru': sim_pin_lru(events, pass_keys, cap, 'none'),
            'lru_pin_previous_pass': sim_pin_lru(events, pass_keys, cap, 'prev'),
            'lru_pin_current_and_previous_pass': sim_pin_lru(events, pass_keys, cap, 'curprev'),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--out')
    args = ap.parse_args()
    trace, passes, roles, seq, flat = load_decode_sequences(args.trace)
    out = {
        'schema': 'qwen4boom.predictive-cache-policy-replay.v1',
        'trace': args.trace,
        'frequency_skew': frequency_skew(flat),
        'oracle_static_frequency_same_distribution_upper_reference': oracle_static_frequency(flat),
        'static_frequency_cross_domain': evaluate_static_frequency(flat),
        'next_expert_prediction_replay': evaluate_transition_predictors(seq),
        'previous_pass_pinning_replay': evaluate_previous_pass_pinning(trace, passes, roles),
        'limitations': [
            'Replay uses only math/code nospec decode traces; it is not a runtime patch and does not measure wall-clock prefetch overlap.',
            'Cross-domain train/test results show whether a statically packaged predictor generalizes; within-case holdout is small.',
            'Prediction overlap is evaluated before cache integration because persistence pinning already shows little benefit over LRU and conditional predictors do not robustly beat persistence.',
        ],
    }
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
