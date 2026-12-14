#!/usr/bin/env python3
"""Offline hierarchical-indexer retrieval screen from captured production indexer tensors.

This is a retrieval-operator screen only. It does not measure downstream quality.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from captured_kvq_compressed_screen import qcap_records


def tensor(path):
    rec = qcap_records(path)[-1]
    n0, n1, n2, n3 = rec['ne']
    if n3 != 1:
        raise ValueError(f'unexpected rank in {path}: {rec["ne"]}')
    return rec['payload'].reshape((n2, n1, n0)).astype(np.float32, copy=False)


def scores(keys, query):
    # keys [npool,dim], query [nhead,dim]; production indexer sums ReLU per-head dot products.
    return np.maximum(keys @ query.T, 0.0).sum(axis=1)/np.sqrt(float(keys.shape[1]))


def kmeans(x, ncent, seed=0, iters=30):
    rng = np.random.default_rng(seed)
    cent = x[rng.choice(len(x), size=ncent, replace=False)].copy()
    assign = np.full(len(x), -1, dtype=np.int32)
    x2 = (x*x).sum(axis=1)
    for _ in range(iters):
        d = x2[:, None] + (cent*cent).sum(axis=1)[None, :] - 2.0*(x @ cent.T)
        new = d.argmin(axis=1).astype(np.int32)
        if np.array_equal(new, assign):
            break
        assign = new
        for c in range(ncent):
            m = assign == c
            if m.any():
                cent[c] = x[m].mean(axis=0)
    return cent, assign


def eval_method(keys, qpos, ncent, nsel, method, cache):
    nvis = len(keys)
    exact = scores(keys, qpos)
    truth = set(np.argsort(-exact)[:16].tolist())
    ck = (method, ncent, nvis)
    if ck not in cache:
        if method == 'kmeans':
            cache[ck] = kmeans(keys, ncent, seed=17, iters=30)
        elif method == 'contiguous':
            assign = (np.arange(nvis)*ncent//nvis).astype(np.int32)
            cent = np.stack([keys[assign == c].mean(axis=0) for c in range(ncent)])
            cache[ck] = (cent, assign)
        else:
            raise ValueError(method)
    cent, assign = cache[ck]
    cs = scores(cent, qpos)
    chosen = np.argsort(-cs)[:nsel]
    cand = np.concatenate([np.flatnonzero(assign == c) for c in chosen]) if len(chosen) else np.array([], dtype=np.int64)
    if len(cand):
        local = np.argsort(-exact[cand])[:16]
        pred = set(cand[local].tolist())
    else:
        pred = set()
    # Oracle-cluster upper bound: choose clusters containing the most truth, then exact rescore.
    counts = []
    for c in range(ncent):
        members = np.flatnonzero(assign == c)
        counts.append((len(set(members.tolist()) & truth), c))
    chosen_o = [c for _, c in sorted(counts, reverse=True)[:nsel]]
    cand_o = np.concatenate([np.flatnonzero(assign == c) for c in chosen_o]) if chosen_o else np.array([], dtype=np.int64)
    oracle_cluster_hit = len(truth & set(cand_o.tolist()))/16.0 if len(cand_o) else 0.0
    rows_scanned = ncent + len(cand)
    return {
        'recall16': len(truth & pred)/16.0,
        'oracle_cluster_recall16_upper': oracle_cluster_hit,
        'rows_scanned': int(rows_scanned),
        'scan_ratio_vs_flat': float(rows_scanned/nvis),
        'candidate_rows': int(len(cand)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[4095, 6143, 7679, 8191])
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.capture_dir, 'indexer_q-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    rows = []
    for layer in layers:
        q = tensor(os.path.join(args.capture_dir, f'indexer_q-{layer}.qcap'))
        k = tensor(os.path.join(args.capture_dir, f'indexer_k-{layer}.qcap'))
        # qcap layout: q [token,head,dim], pooled [pool,1,dim]
        keys_all = k[:, 0, :]
        for pos in args.positions:
            if pos >= q.shape[0]:
                continue
            nvis = min(len(keys_all), pos//4 + 1)
            keys = keys_all[:nvis]
            qpos = q[pos]
            exact = scores(keys, qpos)
            item = {'layer': layer, 'position': pos, 'visible_pools': int(nvis), 'methods': {}}
            cache = {}
            for method in ['contiguous', 'kmeans']:
                vals = []
                for ncent, sels in [(64, [4, 8, 16]), (128, [4, 8, 16, 32]), (256, [8, 16, 32])]:
                    for nsel in sels:
                        if nsel <= ncent:
                            r = eval_method(keys, qpos, ncent, nsel, method, cache)
                            r['clusters'] = ncent
                            r['selected_clusters'] = nsel
                            vals.append(r)
                item['methods'][method] = vals
            rows.append(item)
    flat = []
    for r in rows:
        for meth, vals in r['methods'].items():
            for v in vals:
                flat.append({'method': meth, **v})
    grouped = {}
    for v in flat:
        key = (v['method'], v['clusters'], v['selected_clusters'])
        grouped.setdefault(key, []).append(v)
    summary = []
    for (meth, ncent, nsel), vals in sorted(grouped.items()):
        summary.append({
            'method': meth, 'clusters': ncent, 'selected_clusters': nsel,
            'cases': len(vals),
            'recall16_mean': float(np.mean([v['recall16'] for v in vals])),
            'recall16_min': float(np.min([v['recall16'] for v in vals])),
            'oracle_cluster_recall16_upper_mean': float(np.mean([v['oracle_cluster_recall16_upper'] for v in vals])),
            'rows_scanned_mean': float(np.mean([v['rows_scanned'] for v in vals])),
            'scan_ratio_vs_flat_mean': float(np.mean([v['scan_ratio_vs_flat'] for v in vals])),
        })
    doc = {
        'schema': 'qwen4boom.hierarchical-indexer-retrieval-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RETRIEVAL_OPERATOR_SCREEN_NOT_QUALITY_PROOF',
        'capture_dir': args.capture_dir,
        'positions': args.positions,
        'boundary': 'offline exact ReLU indexer scoring on captured production tensors under top64 runtime; hierarchical methods are simulated posthoc and recall is measured against exact flat top16 pools. No downstream quality, training, runtime implementation, or long-context scaling proof.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(flat), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
