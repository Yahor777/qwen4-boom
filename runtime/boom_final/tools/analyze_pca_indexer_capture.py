#!/usr/bin/env python3
"""Low-rank/PCA compressed indexer retrieval operator screen."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from analyze_hierarchical_indexer_capture import tensor, scores


def q8_dequant(x):
    out = np.empty_like(x, dtype=np.float32)
    for start in range(0, x.shape[1], 32):
        block = x[:, start:start + 32]
        scale = np.max(np.abs(block), axis=1, keepdims=True)/127.0
        scale[scale == 0] = 1.0
        q = np.round(block/scale).clip(-127, 127)
        out[:, start:start + 32] = q*scale
    return out


def eval_pair(exact_keys, exact_q, approx_keys, approx_q):
    exact = scores(exact_keys, exact_q)
    approx = scores(approx_keys, approx_q)
    truth = set(np.argsort(-exact)[:16].tolist())
    pred16 = set(np.argsort(-approx)[:16].tolist())
    out = {
        'recall16_direct': len(truth & pred16)/16.0,
        'score_pearson': float(np.corrcoef(exact, approx)[0, 1]),
    }
    for ncand in [32, 64, 128]:
        cand = set(np.argsort(-approx)[:ncand].tolist())
        out[f'top16_truth_in_pqtop{ncand}_recall'] = len(truth & cand)/16.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[6143, 7167, 7679, 8191])
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.capture_dir, 'indexer_q-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    rows = []
    for layer in layers:
        q = tensor(os.path.join(args.capture_dir, f'indexer_q-{layer}.qcap'))
        k = tensor(os.path.join(args.capture_dir, f'indexer_k-{layer}.qcap'))
        keys_all = k[:, 0, :]
        for pos in args.positions:
            if pos >= q.shape[0]:
                continue
            nvis = min(len(keys_all), pos//4 + 1)
            keys = keys_all[:nvis].astype(np.float32)
            qpos = q[pos].astype(np.float32)
            item = {'layer': layer, 'position': pos, 'visible_pools': int(nvis), 'methods': {}}
            # PCA basis fitted only on the visible prefix, avoiding future-key leakage.
            centered = keys - keys.mean(axis=0, keepdims=True)
            u, sv, vt = np.linalg.svd(centered, full_matrices=False)
            total = float((sv*sv).sum())
            for rank in [16, 32, 64]:
                basis = vt[:rank].T.astype(np.float32)
                kp = keys @ basis
                qp = qpos @ basis
                kq = q8_dequant(kp)
                r = eval_pair(keys, qpos, kq, qp)
                r['bytes_per_pool_row'] = rank + 2*((rank + 31)//32)  # int8 data + fp16 block scales
                r['basis_bytes_per_layer_fp16'] = 128*rank*2
                r['explained_variance'] = float((sv[:rank]*sv[:rank]).sum()/max(total, 1e-30))
                item['methods'][f'pca{rank}_q8'] = r
            rows.append(item)
    grouped = {}
    for row in rows:
        for meth, val in row['methods'].items():
            grouped.setdefault(meth, []).append(val)
    summary = []
    for meth, vals in sorted(grouped.items()):
        summary.append({
            'method': meth,
            'cases': len(vals),
            'recall16_direct_mean': float(np.mean([v['recall16_direct'] for v in vals])),
            'recall16_direct_min': float(np.min([v['recall16_direct'] for v in vals])),
            'top16_truth_in_pqtop32_recall_mean': float(np.mean([v['top16_truth_in_pqtop32_recall'] for v in vals])),
            'top16_truth_in_pqtop64_recall_mean': float(np.mean([v['top16_truth_in_pqtop64_recall'] for v in vals])),
            'top16_truth_in_pqtop128_recall_mean': float(np.mean([v['top16_truth_in_pqtop128_recall'] for v in vals])),
            'score_pearson_mean': float(np.mean([v['score_pearson'] for v in vals])),
            'explained_variance_mean': float(np.mean([v['explained_variance'] for v in vals])),
            'bytes_per_pool_row': vals[0]['bytes_per_pool_row'],
            'basis_bytes_per_layer_fp16': vals[0]['basis_bytes_per_layer_fp16'],
        })
    doc = {
        'schema': 'qwen4boom.pca-indexer-retrieval-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RETRIEVAL_OPERATOR_SCREEN_NOT_QUALITY_PROOF',
        'capture_dir': args.capture_dir,
        'positions': args.positions,
        'boundary': 'offline PCA projection plus q8 simulation on captured production indexer tensors. PCA basis is refit separately on each visible prefix, so this is optimistic relative to a streaming deployment; construction/update cost, downstream quality, runtime implementation and long-context scaling are not measured. Candidate recall rows are upper bounds for a second-stage exact/q8 rescore, not direct quality.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(rows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
