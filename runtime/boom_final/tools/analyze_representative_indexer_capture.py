#!/usr/bin/env python3
"""Cluster-representative indexer retrieval operator screen."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from analyze_hierarchical_indexer_capture import tensor, scores, kmeans


def representatives(keys, assign, ncent, nrep):
    reps = []
    for c in range(ncent):
        members = np.flatnonzero(assign == c)
        if len(members) == 0:
            reps.append(np.array([], dtype=np.int64))
            continue
        x = keys[members]
        cent = x.mean(axis=0)
        # medoid first, then farthest-first diversity in key space
        d = ((x - cent)**2).sum(axis=1)
        chosen = [int(np.argmin(d))]
        while len(chosen) < min(nrep, len(members)):
            cur = x[chosen]
            dist = ((x[:, None, :] - cur[None, :, :])**2).sum(axis=2).min(axis=1)
            dist[chosen] = -1
            chosen.append(int(np.argmax(dist)))
        reps.append(members[np.array(chosen, dtype=np.int64)])
    return reps


def eval_rep(keys, qpos, ncent, nsel, nrep, cache):
    nvis = len(keys)
    exact = scores(keys, qpos)
    truth = set(np.argsort(-exact)[:16].tolist())
    ck = (ncent, nrep, nvis)
    if ck not in cache:
        cent, assign = kmeans(keys, ncent, seed=29, iters=30)
        reps = representatives(keys, assign, ncent, nrep)
        cache[ck] = (cent, assign, reps)
    cent, assign, reps = cache[ck]
    cluster_score = np.zeros(ncent, dtype=np.float32)
    rep_count = 0
    for c, rr in enumerate(reps):
        if len(rr):
            cluster_score[c] = scores(keys[rr], qpos).max()
            rep_count += len(rr)
    chosen = np.argsort(-cluster_score)[:nsel]
    cand = np.concatenate([np.flatnonzero(assign == c) for c in chosen]) if len(chosen) else np.array([], dtype=np.int64)
    if len(cand):
        pred = set(cand[np.argsort(-exact[cand])[:16]].tolist())
    else:
        pred = set()
    scanned = rep_count + len(cand)
    return {
        'recall16': len(truth & pred)/16.0,
        'rows_scanned': int(scanned),
        'scan_ratio_vs_flat': float(scanned/nvis),
        'representative_rows_scanned': int(rep_count),
        'member_rows_rescanned': int(len(cand)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[4095, 6143, 7679, 8191])
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.capture_dir, 'indexer_q-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    configs = []
    for ncent in [64, 128]:
        for nrep in [1, 2, 4]:
            for nsel in [4, 8, 16]:
                if nsel <= ncent:
                    configs.append((ncent, nrep, nsel))
    rows = []
    for layer in layers:
        q = tensor(os.path.join(args.capture_dir, f'indexer_q-{layer}.qcap'))
        k = tensor(os.path.join(args.capture_dir, f'indexer_k-{layer}.qcap'))
        keys_all = k[:, 0, :]
        for pos in args.positions:
            if pos >= q.shape[0]:
                continue
            nvis = min(len(keys_all), pos//4 + 1)
            keys = keys_all[:nvis]
            cache = {}
            vals = []
            for ncent, nrep, nsel in configs:
                if ncent <= nvis:
                    r = eval_rep(keys, q[pos], ncent, nsel, nrep, cache)
                    r.update({'clusters': ncent, 'representatives_per_cluster': nrep, 'selected_clusters': nsel})
                    vals.append(r)
            rows.append({'layer': layer, 'position': pos, 'visible_pools': int(nvis), 'configs': vals})
    flat = [v for row in rows for v in row['configs']]
    grouped = {}
    for v in flat:
        key = (v['clusters'], v['representatives_per_cluster'], v['selected_clusters'])
        grouped.setdefault(key, []).append(v)
    summary = []
    for (ncent, nrep, nsel), vals in sorted(grouped.items()):
        summary.append({
            'clusters': ncent, 'representatives_per_cluster': nrep, 'selected_clusters': nsel,
            'cases': len(vals),
            'recall16_mean': float(np.mean([v['recall16'] for v in vals])),
            'recall16_min': float(np.min([v['recall16'] for v in vals])),
            'rows_scanned_mean': float(np.mean([v['rows_scanned'] for v in vals])),
            'scan_ratio_vs_flat_mean': float(np.mean([v['scan_ratio_vs_flat'] for v in vals])),
            'representative_rows_scanned_mean': float(np.mean([v['representative_rows_scanned'] for v in vals])),
            'member_rows_rescanned_mean': float(np.mean([v['member_rows_rescanned'] for v in vals])),
        })
    doc = {
        'schema': 'qwen4boom.representative-indexer-retrieval-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RETRIEVAL_OPERATOR_SCREEN_NOT_QUALITY_PROOF',
        'capture_dir': args.capture_dir,
        'positions': args.positions,
        'boundary': 'offline exact ReLU indexer scoring on captured production tensors. Cluster representatives are medoid plus farthest-first diverse keys; selection uses max representative score then exact member rescore. Index construction/update cost, downstream quality and runtime implementation are not measured.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(flat), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
