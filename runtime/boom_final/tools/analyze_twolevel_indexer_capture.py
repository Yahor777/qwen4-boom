#!/usr/bin/env python3
"""Two-level hierarchical indexer retrieval operator screen."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from captured_kvq_compressed_screen import qcap_records
from analyze_hierarchical_indexer_capture import tensor, scores, kmeans


def twolevel(keys, qpos, nfine, ncoarse, coarse_sel, fine_sel, cache):
    nvis = len(keys)
    exact = scores(keys, qpos)
    truth = set(np.argsort(-exact)[:16].tolist())
    ck = (nfine, ncoarse, nvis)
    if ck not in cache:
        fine_cent, fine_assign = kmeans(keys, nfine, seed=19, iters=30)
        coarse_cent, coarse_assign = kmeans(fine_cent, ncoarse, seed=23, iters=30)
        cache[ck] = (fine_cent, fine_assign, coarse_cent, coarse_assign)
    fine_cent, fine_assign, coarse_cent, coarse_assign = cache[ck]
    cs = scores(coarse_cent, qpos)
    chosen_coarse = np.argsort(-cs)[:coarse_sel]
    fine_ids = np.flatnonzero(np.isin(coarse_assign, chosen_coarse))
    fs = scores(fine_cent[fine_ids], qpos)
    chosen_local = np.argsort(-fs)[:fine_sel]
    chosen_fine = fine_ids[chosen_local]
    cand = np.concatenate([np.flatnonzero(fine_assign == c) for c in chosen_fine]) if len(chosen_fine) else np.array([], dtype=np.int64)
    if len(cand):
        pred = set(cand[np.argsort(-exact[cand])[:16]].tolist())
    else:
        pred = set()
    # Oracle stage upper bound: best possible fine clusters by truth membership, ignoring scoring errors.
    counts = []
    for c in range(nfine):
        members = np.flatnonzero(fine_assign == c)
        counts.append((len(set(members.tolist()) & truth), c))
    oracle_fine = [c for _, c in sorted(counts, reverse=True)[:fine_sel]]
    cand_o = np.concatenate([np.flatnonzero(fine_assign == c) for c in oracle_fine]) if oracle_fine else np.array([], dtype=np.int64)
    oracle_hit = len(truth & set(cand_o.tolist()))/16.0 if len(cand_o) else 0.0
    scanned = ncoarse + len(fine_ids) + len(cand)
    return {
        'recall16': len(truth & pred)/16.0,
        'oracle_fine_recall16_upper': oracle_hit,
        'rows_scanned': int(scanned),
        'scan_ratio_vs_flat': float(scanned/nvis),
        'coarse_centroids_scanned': int(ncoarse),
        'fine_centroids_scanned': int(len(fine_ids)),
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
    configs = [
        (128, 16, 4, 4), (128, 16, 4, 8), (128, 32, 8, 8), (128, 32, 8, 16),
        (256, 32, 8, 8), (256, 32, 8, 16), (256, 64, 16, 16),
        (512, 32, 8, 8), (512, 32, 8, 16), (512, 64, 16, 16),
    ]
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
            for nfine, ncoarse, cs, fs in configs:
                if nfine <= nvis and ncoarse <= nfine:
                    r = twolevel(keys, q[pos], nfine, ncoarse, cs, fs, cache)
                    r.update({'fine_clusters': nfine, 'coarse_clusters': ncoarse, 'selected_coarse': cs, 'selected_fine': fs})
                    vals.append(r)
            rows.append({'layer': layer, 'position': pos, 'visible_pools': int(nvis), 'configs': vals})
    flat = []
    for row in rows:
        for v in row['configs']:
            flat.append(v)
    grouped = {}
    for v in flat:
        key = (v['fine_clusters'], v['coarse_clusters'], v['selected_coarse'], v['selected_fine'])
        grouped.setdefault(key, []).append(v)
    summary = []
    for key, vals in sorted(grouped.items()):
        nfine, ncoarse, cs, fs = key
        summary.append({
            'fine_clusters': nfine, 'coarse_clusters': ncoarse, 'selected_coarse': cs, 'selected_fine': fs,
            'cases': len(vals),
            'recall16_mean': float(np.mean([v['recall16'] for v in vals])),
            'recall16_min': float(np.min([v['recall16'] for v in vals])),
            'oracle_fine_recall16_upper_mean': float(np.mean([v['oracle_fine_recall16_upper'] for v in vals])),
            'rows_scanned_mean': float(np.mean([v['rows_scanned'] for v in vals])),
            'scan_ratio_vs_flat_mean': float(np.mean([v['scan_ratio_vs_flat'] for v in vals])),
            'fine_centroids_scanned_mean': float(np.mean([v['fine_centroids_scanned'] for v in vals])),
            'member_rows_rescanned_mean': float(np.mean([v['member_rows_rescanned'] for v in vals])),
        })
    doc = {
        'schema': 'qwen4boom.twolevel-indexer-retrieval-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RETRIEVAL_OPERATOR_SCREEN_NOT_QUALITY_PROOF',
        'capture_dir': args.capture_dir,
        'positions': args.positions,
        'boundary': 'offline exact ReLU indexer scoring on captured production tensors under top64 runtime. Two-level kmeans is simulated posthoc; index construction cost, update policy, downstream quality and runtime implementation are not measured. Recall is against exact flat top16 pools, not proof of BF16/noninferior output quality.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(flat), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
