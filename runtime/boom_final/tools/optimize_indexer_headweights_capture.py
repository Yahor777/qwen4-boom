#!/usr/bin/env python3
"""Bounded operator screen: can nonuniform indexer head weights better match attention mass?"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from captured_kvq_compressed_screen import qcap_records
from analyze_hierarchical_indexer_capture import tensor as tensor_last


def tensor(path):
    rec = qcap_records(path)[-1]
    n0, n1, n2, n3 = rec['ne']
    if n3 != 1:
        raise ValueError(f'unexpected rank in {path}: {rec["ne"]}')
    return rec['payload'].reshape((n2, n1, n0)).astype(np.float32, copy=False)


def relu_dots(keys, queries):
    # keys [npool,d], queries [npos,4,d] -> [npos,npool,4]
    out = np.empty((queries.shape[0], len(keys), queries.shape[1]), dtype=np.float32)
    for h in range(queries.shape[1]):
        out[:, :, h] = np.maximum(keys @ queries[:, h, :].T, 0.0).T
    return out


def mass_by_pool(q, k, positions, npool):
    # returns [npos,nha,npool] exact causal softmax attention mass per completed pool
    hq = q.shape[1]
    hkv = k.shape[1]
    group = hq//hkv
    scale = 1.0/np.sqrt(float(q.shape[2]))
    out = np.zeros((len(positions), hq, npool), dtype=np.float32)
    for pi, pos in enumerate(positions):
        logits = np.empty((hq, pos + 1), dtype=np.float32)
        for kvh in range(hkv):
            hs = slice(kvh*group, (kvh + 1)*group)
            lg = (k[:pos + 1, kvh, :] @ q[pos, hs, :].T)*scale
            logits[hs, :] = lg.T
        logits64 = logits.astype(np.float64)
        logits64 -= logits64.max(axis=1, keepdims=True)
        probs = np.exp(logits64)
        probs /= probs.sum(axis=1, keepdims=True)
        pos_indices = np.arange(pos + 1)
        pool_index = np.minimum(pos_indices//4, npool - 1)
        # only completed pools are meaningful; the final partial pool is handled as tail at selection time
        for pool in range(npool):
            members = (pool_index == pool) & (pos_indices + 4 <= pos + 1)
            if np.any(members):
                out[pi, :, pool] = probs[:, members].sum(axis=1).astype(np.float32)
    return out


def eval_weights(rdots, poolmass, positions, weights):
    # weights [nsamples,4]; returns mean selected attention mass per position
    scores = np.einsum('pnh,wh->wpn', rdots, weights)
    vals = []
    for wi in range(len(weights)):
        for pi, pos in enumerate(positions):
            nvis_pool = min(poolmass.shape[2], pos//4 + 1)
            sc = scores[wi, pi, :nvis_pool]
            top = np.argsort(-sc)[:16]
            mass = poolmass[pi, :, top].sum(axis=1)
            # add exact causal tail positions mass approximately: tail is outside completed-pool table,
            # use oracle-selected tail contribution omitted consistently across methods.
            vals.append(float(mass.mean()))
    return np.array(vals, dtype=np.float32).reshape(len(weights), len(positions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('qkv_capture_dir')
    ap.add_argument('indexer_capture_dir')
    ap.add_argument('output')
    ap.add_argument('--samples', type=int, default=768)
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.qkv_capture_dir, 'qsa_qcur-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    rng = np.random.default_rng(37)
    results = []
    for layer in layers:
        q = tensor(os.path.join(args.qkv_capture_dir, f'qsa_qcur-{layer}.qcap'))
        k = tensor(os.path.join(args.qkv_capture_dir, f'qsa_kcur-{layer}.qcap'))
        iq = tensor_last(os.path.join(args.indexer_capture_dir, f'indexer_q-{layer}.qcap'))
        ik = tensor_last(os.path.join(args.indexer_capture_dir, f'indexer_k-{layer}.qcap'))
        keys_all = ik[:, 0, :]
        positions = np.linspace(4095, 8191, 16, dtype=int).tolist()
        # completed pools are visible up to pos; keys beyond current visibility are excluded.
        maxvis = min(len(keys_all), max(positions)//4 + 1)
        keys = keys_all[:maxvis]
        qs = np.stack([iq[pos] for pos in positions], axis=0)
        rd = relu_dots(keys, qs)
        pm = mass_by_pool(q, k, positions, maxvis)
        train_idx = np.arange(0, 16, 2)
        test_idx = np.arange(1, 16, 2)
        # uniform baseline plus random positive weights; scale invariant, normalize sum=1.
        weights = np.vstack([np.full((1, 4), 0.25, dtype=np.float32), rng.dirichlet(np.ones(4), size=args.samples).astype(np.float32)])
        vals = eval_weights(rd, pm, positions, weights)
        train_mean = vals[:, train_idx].mean(axis=1)
        order = np.argsort(-train_mean)
        best_i = int(order[0])
        uniform_i = 0
        row = {
            'layer': layer,
            'positions': positions,
            'uniform_weights': weights[uniform_i].tolist(),
            'best_weights': weights[best_i].tolist(),
            'uniform_train_mass': float(vals[uniform_i, train_idx].mean()),
            'uniform_test_mass': float(vals[uniform_i, test_idx].mean()),
            'best_train_mass': float(vals[best_i, train_idx].mean()),
            'best_test_mass': float(vals[best_i, test_idx].mean()),
            'train_gain': float(vals[best_i, train_idx].mean() - vals[uniform_i, train_idx].mean()),
            'test_gain': float(vals[best_i, test_idx].mean() - vals[uniform_i, test_idx].mean()),
        }
        # oracle top16 pools upper bound under same pooling, mean across heads/positions
        oracle = []
        for pi, pos in enumerate(positions):
            nvis_pool = min(pm.shape[2], pos//4 + 1)
            # selection is shared across attention heads, so optimize mean head mass across pools
            meanpool = pm[pi, :, :nvis_pool].mean(axis=0)
            top = np.argsort(-meanpool)[:16]
            oracle.append(float(pm[pi, :, top].sum(axis=1).mean()))
        row['oracle_mean_headmass_top16pools'] = float(np.mean(oracle))
        results.append(row)
    doc = {
        'schema': 'qwen4boom.indexer-headweight-operator-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'OPERATOR_SCREEN_NOT_TRAINED_MODEL_OR_QUALITY_PROOF',
        'samples': int(args.samples),
        'boundary': 'random positive head-weight search on captured tensors. Objective is exact attention mass captured by top16 complete pools, averaged across attention heads; causal tail contribution is omitted consistently. Train/test positions are interleaved but same documents/layers, so this is only a capacity/flexibility screen, not downstream quality or retraining proof.',
        'overall': {
            'uniform_test_mass_mean': float(np.mean([r['uniform_test_mass'] for r in results])),
            'best_test_mass_mean': float(np.mean([r['best_test_mass'] for r in results])),
            'test_gain_mean': float(np.mean([r['test_gain'] for r in results])),
            'oracle_mean': float(np.mean([r['oracle_mean_headmass_top16pools'] for r in results])),
        },
        'results': results,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'layers': len(results), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
