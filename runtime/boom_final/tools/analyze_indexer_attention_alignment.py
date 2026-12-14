#!/usr/bin/env python3
"""Measure how much exact attention mass the flat indexer-selected pools capture."""
import argparse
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
    ap.add_argument('--positions', type=int, nargs='+', default=[4095, 6143, 7679, 8191])
    args = ap.parse_args()
    rows = []
    import glob
    qfiles = sorted(glob.glob(os.path.join(args.qkv_capture_dir, 'qsa_qcur-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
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
            if pos >= q.shape[0] or pos >= iq.shape[0]:
                continue
            nvis_pool = min(len(keys_all), pos//4 + 1)
            iscore = indexer_scores(keys_all[:nvis_pool], iq[pos])
            top_pools = np.argsort(-iscore)[:16]
            selected = set()
            for pool in top_pools:
                for z in range(4):
                    p = int(pool)*4 + z
                    if p <= pos:
                        selected.add(p)
            # QSA also retains the incomplete causal tail of up to kpool-1 positions.
            selected.update(range(max(0, pos - 2), pos + 1))
            sel = np.array(sorted(selected), dtype=np.int64)
            logits = np.empty((hq, pos + 1), dtype=np.float32)
            for kvh in range(hkv):
                hs = slice(kvh*group, (kvh + 1)*group)
                lg = (k[:pos + 1, kvh, :] @ q[pos, hs, :].T)*scale
                logits[hs, :] = lg.T
            logits64 = logits.astype(np.float64)
            mx = logits64.max(axis=1, keepdims=True)
            probs = np.exp(logits64 - mx)
            probs /= probs.sum(axis=1, keepdims=True)
            # Deployable shared oracle: one pool set for all attention heads, chosen by mean attention mass per pool.
            poolmass = np.zeros((hq, nvis_pool), dtype=np.float64)
            pos_indices = np.arange(pos + 1)
            pool_index = pos_indices//4
            for pool in range(nvis_pool):
                members = (pool_index == pool) & (pos_indices <= pos)
                if np.any(members):
                    poolmass[:, pool] = probs[:, members].sum(axis=1)
            meanpool = poolmass.mean(axis=0)
            shared_pools = np.argsort(-meanpool)[:16]
            shared = set()
            for pool in shared_pools:
                for z in range(4):
                    pp = int(pool)*4 + z
                    if pp <= pos:
                        shared.add(pp)
            shared.update(range(max(0, pos - 2), pos + 1))
            shared_sel = np.array(sorted(shared), dtype=np.int64)
            for h in range(hq):
                order = np.argsort(-probs[h])
                oracle = set(int(x) for x in order[:64])
                oracle.update(range(max(0, pos - 2), pos + 1))
                oracle_sel = np.array(sorted(oracle), dtype=np.int64)
                kvh = h//group
                vv = v[:pos + 1, kvh, :].astype(np.float64)
                full = probs[h] @ vv
                def trunc_stats(indices):
                    w = probs[h, indices]
                    mass = float(w.sum())
                    w = w/max(mass, 1e-300)
                    out = w @ vv[indices]
                    denom = max(float(np.linalg.norm(out)*np.linalg.norm(full)), 1e-300)
                    return {
                        'mass': mass,
                        'cosine': float((out @ full)/denom),
                        'rel_l2': float(np.linalg.norm(out - full)/max(float(np.linalg.norm(full)), 1e-300)),
                    }
                rows.append({
                    'layer': layer, 'position': pos, 'head': h,
                    'indexer_positions': int(len(sel)),
                    'indexer': trunc_stats(sel),
                    'oracle64': trunc_stats(oracle_sel),
                    'shared_pool_oracle64': trunc_stats(shared_sel),
                    'indexer_score_top16_pool_min': int(top_pools.min()),
                    'indexer_score_top16_pool_max': int(top_pools.max()),
                })
    grouped = {}
    for r in rows:
        grouped.setdefault((r['layer'], r['position']), []).append(r)
    summary = {}
    for (layer, pos), vals in sorted(grouped.items()):
        summary[f'layer{layer}_pos{pos}'] = {
            'cases': len(vals),
            'indexer_mass_mean': float(np.mean([v['indexer']['mass'] for v in vals])),
            'indexer_mass_p10': float(np.quantile([v['indexer']['mass'] for v in vals], 0.1)),
            'indexer_cosine_mean': float(np.mean([v['indexer']['cosine'] for v in vals])),
            'indexer_rel_l2_mean': float(np.mean([v['indexer']['rel_l2'] for v in vals])),
            'oracle64_mass_mean': float(np.mean([v['oracle64']['mass'] for v in vals])),
            'oracle64_cosine_mean': float(np.mean([v['oracle64']['cosine'] for v in vals])),
            'oracle64_rel_l2_mean': float(np.mean([v['oracle64']['rel_l2'] for v in vals])),
            'shared_pool_oracle64_mass_mean': float(np.mean([v['shared_pool_oracle64']['mass'] for v in vals])),
            'shared_pool_oracle64_cosine_mean': float(np.mean([v['shared_pool_oracle64']['cosine'] for v in vals])),
            'shared_pool_oracle64_rel_l2_mean': float(np.mean([v['shared_pool_oracle64']['rel_l2'] for v in vals])),
        }
    all_indexer_mass = [v['indexer']['mass'] for v in rows]
    all_oracle_mass = [v['oracle64']['mass'] for v in rows]
    doc = {
        'schema': 'qwen4boom.indexer-attention-alignment-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'OPERATOR_ALIGNMENT_SCREEN_NOT_DOWNSTREAM_QUALITY',
        'positions': args.positions,
        'overall': {
            'cases': len(rows),
            'indexer_mass_mean': float(np.mean(all_indexer_mass)),
            'indexer_mass_p10': float(np.quantile(all_indexer_mass, 0.1)),
            'oracle64_mass_mean': float(np.mean(all_oracle_mass)),
            'indexer_cosine_mean': float(np.mean([v['indexer']['cosine'] for v in rows])),
            'indexer_rel_l2_mean': float(np.mean([v['indexer']['rel_l2'] for v in rows])),
            'oracle64_cosine_mean': float(np.mean([v['oracle64']['cosine'] for v in rows])),
            'oracle64_rel_l2_mean': float(np.mean([v['oracle64']['rel_l2'] for v in rows])),
            'shared_pool_oracle64_mass_mean': float(np.mean([v['shared_pool_oracle64']['mass'] for v in rows])),
            'shared_pool_oracle64_cosine_mean': float(np.mean([v['shared_pool_oracle64']['cosine'] for v in rows])),
            'shared_pool_oracle64_rel_l2_mean': float(np.mean([v['shared_pool_oracle64']['rel_l2'] for v in rows])),
        },
        'boundary': 'compares exact flat indexer top16 pools+tail against exact attention softmax on runtime captures. oracle64 is per-head and unattainable by a shared index; shared_pool_oracle64 is the deployable pooled upper bound. Attention capture is production baseline and indexer capture is top64 runtime; layer3 is cleanest because no prior sparse-attention divergence, later layers are diagnostic. Teacher-forced operator evidence only, not downstream/BF16 quality proof.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(rows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
