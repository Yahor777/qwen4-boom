#!/usr/bin/env python3
"""Compressed-key indexer retrieval operator screen (q8/PQ simulation)."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from analyze_hierarchical_indexer_capture import tensor, scores, kmeans


def q8_dequant(x):
    out = np.empty_like(x, dtype=np.float32)
    for start in range(0, x.shape[1], 32):
        block = x[:, start:start + 32]
        scale = np.max(np.abs(block), axis=1, keepdims=True)/127.0
        scale[scale == 0] = 1.0
        q = np.round(block/scale).clip(-127, 127)
        out[:, start:start + 32] = q*scale
    return out


def pq_train_encode(x, nsub, ncent=256, seed=0):
    dim = x.shape[1]
    subdim = dim//nsub
    assert dim % nsub == 0
    codebooks = []
    codes = np.empty((len(x), nsub), dtype=np.uint8 if ncent <= 256 else np.uint16)
    rng = np.random.default_rng(seed)
    for s in range(nsub):
        xs = x[:, s*subdim:(s + 1)*subdim]
        # subsample kmeans points if needed; here contexts are small enough for exact Lloyd iterations
        cent, assign = kmeans(xs, min(ncent, len(xs)), seed=seed + s, iters=25)
        codebooks.append(cent.astype(np.float32))
        codes[:, s] = assign.astype(codes.dtype)
    return codebooks, codes, subdim


def pq_decode(codebooks, codes, nsub, subdim):
    out = np.empty((len(codes), nsub*subdim), dtype=np.float32)
    for s, cb in enumerate(codebooks):
        out[:, s*subdim:(s + 1)*subdim] = cb[codes[:, s]]
    return out


def eval_recall(exact_keys, approx_keys, qpos):
    exact = scores(exact_keys, qpos)
    approx = scores(approx_keys, qpos)
    truth = set(np.argsort(-exact)[:16].tolist())
    pred = set(np.argsort(-approx)[:16].tolist())
    inter = truth & pred
    return {
        'recall16': len(inter)/16.0,
        'exact_top16_score_mass_recall': float(sum(exact[i] for i in inter)/max(sum(exact[i] for i in truth), 1e-30)),
        'spearman_like_top64_overlap': len(set(np.argsort(-exact)[:64].tolist()) & set(np.argsort(-approx)[:64].tolist()))/64.0,
        'score_pearson': float(np.corrcoef(exact, approx)[0, 1]),
    }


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
            keys = keys_all[:nvis]
            qpos = q[pos]
            item = {'layer': layer, 'position': pos, 'visible_pools': int(nvis), 'methods': {}}
            item['methods']['q8_0_per32block'] = eval_recall(keys, q8_dequant(keys), qpos)
            item['methods']['q8_0_per32block']['bytes_per_pool_row'] = 128 + 8  # 4 blocks x 2-byte scales, approximate
            for nsub in [8, 16, 32]:
                codebooks, codes, subdim = pq_train_encode(keys, nsub, seed=31 + layer + pos//1024)
                recon = pq_decode(codebooks, codes, nsub, subdim)
                r = eval_recall(keys, recon, qpos)
                r['bytes_per_pool_row'] = nsub
                r['subvector_dim'] = subdim
                item['methods'][f'pq256_nsub{nsub}'] = r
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
            'recall16_mean': float(np.mean([v['recall16'] for v in vals])),
            'recall16_min': float(np.min([v['recall16'] for v in vals])),
            'exact_top16_score_mass_recall_mean': float(np.mean([v['exact_top16_score_mass_recall'] for v in vals])),
            'top64_overlap_mean': float(np.mean([v['spearman_like_top64_overlap'] for v in vals])),
            'score_pearson_mean': float(np.mean([v['score_pearson'] for v in vals])),
            'bytes_per_pool_row': vals[0]['bytes_per_pool_row'],
        })
    doc = {
        'schema': 'qwen4boom.compressed-indexer-retrieval-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RETRIEVAL_OPERATOR_SCREEN_NOT_QUALITY_PROOF',
        'capture_dir': args.capture_dir,
        'positions': args.positions,
        'boundary': 'offline simulation on captured production indexer tensors. PQ codebooks are trained separately for each evaluated visible prefix, so this is an optimistic static-index screen; online construction/update cost, downstream quality, runtime implementation and long-context scaling are not measured. Recall is against exact f32 flat top16 pools.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(rows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
