#!/usr/bin/env python3
"""Measure whether adding a dense causal local window repairs sparse-attention operator error."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from captured_kvq_compressed_screen import qcap_records
from analyze_hierarchical_indexer_capture import tensor as tensor_last, scores as indexer_scores


def tensor(path):
    rec = qcap_records(path)[-1]
    n0, n1, n2, n3 = rec['ne']
    if n3 != 1:
        raise ValueError(f'unexpected rank in {path}: {rec["ne"]}')
    return rec['payload'].reshape((n2, n1, n0)).astype(np.float32, copy=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('qkv_capture_dir')
    ap.add_argument('indexer_capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[6143, 7167, 7679, 8191])
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.qkv_capture_dir, 'qsa_qcur-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    rows = []
    for layer in layers:
        q = tensor(os.path.join(args.qkv_capture_dir, f'qsa_qcur-{layer}.qcap'))
        k = tensor(os.path.join(args.qkv_capture_dir, f'qsa_kcur-{layer}.qcap'))
        v = tensor(os.path.join(args.qkv_capture_dir, f'qsa_vcur-{layer}.qcap'))
        iq = tensor_last(os.path.join(args.indexer_capture_dir, f'indexer_q-{layer}.qcap'))
        ik = tensor_last(os.path.join(args.indexer_capture_dir, f'indexer_k-{layer}.qcap'))
        keys_all = ik[:, 0, :]
        hq = q.shape[1]
        hkv = k.shape[1]
        group = hq//hkv
        scale = 1.0/np.sqrt(float(q.shape[2]))
        for pos in args.positions:
            nvis_pool = min(len(keys_all), pos//4 + 1)
            iscore = indexer_scores(keys_all[:nvis_pool], iq[pos])
            top_pools = np.argsort(-iscore)[:16]
            base_sel = set()
            for pool in top_pools:
                for z in range(4):
                    pp = int(pool)*4 + z
                    if pp <= pos:
                        base_sel.add(pp)
            base_sel.update(range(max(0, pos - 2), pos + 1))
            logits = np.empty((hq, pos + 1), dtype=np.float32)
            for kvh in range(hkv):
                hs = slice(kvh*group, (kvh + 1)*group)
                lg = (k[:pos + 1, kvh, :] @ q[pos, hs, :].T)*scale
                logits[hs, :] = lg.T
            logits64 = logits.astype(np.float64)
            logits64 -= logits64.max(axis=1, keepdims=True)
            probs = np.exp(logits64)
            probs /= probs.sum(axis=1, keepdims=True)
            sels = {'indexer_tail3': np.array(sorted(base_sel), dtype=np.int64)}
            # Matched/traffic-increased retrieval-only controls: twice or four times as many selected pools.
            for top_pools_count, label in [(32, 'indexer_top128_tail3'), (64, 'indexer_top256_tail3')]:
                ss = set()
                for pool in np.argsort(-iscore)[:top_pools_count]:
                    for z in range(4):
                        pp = int(pool)*4 + z
                        if pp <= pos:
                            ss.add(pp)
                ss.update(range(max(0, pos - 2), pos + 1))
                sels[label] = np.array(sorted(ss), dtype=np.int64)
            for win in [16, 64, 128]:
                ss = set(base_sel)
                ss.update(range(max(0, pos - win + 1), pos + 1))
                sels[f'indexer_plus_local{win}'] = np.array(sorted(ss), dtype=np.int64)
            for h in range(hq):
                kvh = h//group
                vv = v[:pos + 1, kvh, :].astype(np.float64)
                full = probs[h] @ vv
                row = {'layer': layer, 'position': pos, 'head': h, 'local_mass': {}}
                for win in [3, 16, 64, 128]:
                    row['local_mass'][str(win)] = float(probs[h, max(0, pos - win + 1):pos + 1].sum())
                for name, indices in sels.items():
                    w = probs[h, indices]
                    mass = float(w.sum())
                    w = w/max(mass, 1e-300)
                    out = w @ vv[indices]
                    denom = max(float(np.linalg.norm(out)*np.linalg.norm(full)), 1e-300)
                    row[name] = {
                        'positions': int(len(indices)),
                        'mass': mass,
                        'cosine': float((out @ full)/denom),
                        'rel_l2': float(np.linalg.norm(out - full)/max(float(np.linalg.norm(full)), 1e-300)),
                    }
                rows.append(row)
    grouped = {}
    for r in rows:
        for name in ['indexer_tail3', 'indexer_top128_tail3', 'indexer_top256_tail3', 'indexer_plus_local16', 'indexer_plus_local64', 'indexer_plus_local128']:
            grouped.setdefault(name, []).append(r[name])
    summary = {}
    for name, vals in grouped.items():
        summary[name] = {
            'cases': len(vals),
            'positions_mean': float(np.mean([v['positions'] for v in vals])),
            'mass_mean': float(np.mean([v['mass'] for v in vals])),
            'mass_p10': float(np.quantile([v['mass'] for v in vals], 0.1)),
            'cosine_mean': float(np.mean([v['cosine'] for v in vals])),
            'rel_l2_mean': float(np.mean([v['rel_l2'] for v in vals])),
        }
    doc = {
        'schema': 'qwen4boom.local-window-attention-operator-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'OPERATOR_SCREEN_NOT_DOWNSTREAM_QUALITY_PROOF',
        'positions': args.positions,
        'local_mass_mean': {str(w): float(np.mean([r['local_mass'][str(w)] for r in rows])) for w in [3, 16, 64, 128]},
        'summary': summary,
        'boundary': 'exact attention mass/output statistics on captured tensors. Local-window union is evaluated operatorially; no downstream perplexity/KLD, runtime implementation or traffic-adjusted quality comparison. Captures cover a small moderate-context sample.',
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(rows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
