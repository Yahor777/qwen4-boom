#!/usr/bin/env python3
"""Train/test low-rank compression screen for captured production attention K/V."""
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


def fit_basis(x, rank, train_end):
    mean = x[:train_end].mean(axis=0, keepdims=True).astype(np.float32)
    xc = x[:train_end] - mean
    u, sv, vt = np.linalg.svd(xc, full_matrices=False)
    return mean, vt[:rank].T.astype(np.float32), float((sv[:rank]**2).sum()/max(float((sv**2).sum()), 1e-30))


def project_reconstruct(x, mean, basis):
    z = (x - mean) @ basis
    return z @ basis.T + mean, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('qkv_capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[6143, 7167, 7679, 8191])
    ap.add_argument('--train-end', type=int, default=4096)
    args = ap.parse_args()
    qfiles = sorted(glob.glob(os.path.join(args.qkv_capture_dir, 'qsa_qcur-*.qcap')), key=lambda p: int(os.path.basename(p).split('-')[1].split('.')[0]))
    layers = [int(os.path.basename(p).split('-')[1].split('.')[0]) for p in qfiles]
    rows = []
    for layer in layers:
        q = tensor(os.path.join(args.qkv_capture_dir, f'qsa_qcur-{layer}.qcap'))
        k = tensor(os.path.join(args.qkv_capture_dir, f'qsa_kcur-{layer}.qcap'))
        v = tensor(os.path.join(args.qkv_capture_dir, f'qsa_vcur-{layer}.qcap'))
        hq = q.shape[1]
        hkv = k.shape[1]
        group = hq//hkv
        scale = 1.0/np.sqrt(float(q.shape[2]))
        bases = {}
        for rank in [32, 64, 128]:
            bases[rank] = []
            for kvh in range(hkv):
                km, bk, evk = fit_basis(k[:, kvh, :], rank, args.train_end)
                vm, bv, evv = fit_basis(v[:, kvh, :], rank, args.train_end)
                bases[rank].append((km, bk, vm, bv, evk, evv))
        for pos in args.positions:
            if pos >= q.shape[0]:
                continue
            # exact attention once per position
            logits = np.empty((hq, pos + 1), dtype=np.float32)
            for kvh in range(hkv):
                hs = slice(kvh*group, (kvh + 1)*group)
                lg = (k[:pos + 1, kvh, :] @ q[pos, hs, :].T)*scale
                logits[hs, :] = lg.T
            logits64 = logits.astype(np.float64)
            logits64 -= logits64.max(axis=1, keepdims=True)
            probs = np.exp(logits64)
            probs /= probs.sum(axis=1, keepdims=True)
            exact_out = np.empty((hq, q.shape[2]), dtype=np.float64)
            for h in range(hq):
                exact_out[h] = probs[h] @ v[:pos + 1, h//group, :].astype(np.float64)
            for rank in [32, 64, 128]:
                alogits = np.empty_like(logits)
                vhat = np.empty_like(v[:pos + 1])
                evk = []
                evv = []
                zk_bytes = 0
                zv_bytes = 0
                for kvh in range(hkv):
                    km, bk, vm, bv, ek, ev = bases[rank][kvh]
                    khat, zk = project_reconstruct(k[:pos + 1, kvh, :], km, bk)
                    vh, zv = project_reconstruct(v[:pos + 1, kvh, :], vm, bv)
                    vhat[:, kvh, :] = vh
                    hs = slice(kvh*group, (kvh + 1)*group)
                    lg = (khat @ q[pos, hs, :].T)*scale
                    alogits[hs, :] = lg.T
                    evk.append(ek)
                    evv.append(ev)
                    zk_bytes += zk.shape[1]
                    zv_bytes += zv.shape[1]
                al = alogits.astype(np.float64)
                al -= al.max(axis=1, keepdims=True)
                ap = np.exp(al)
                ap /= ap.sum(axis=1, keepdims=True)
                for h in range(hq):
                    kvh = h//group
                    aout = ap[h] @ vhat[:, kvh, :].astype(np.float64)
                    exact = exact_out[h]
                    denom = max(float(np.linalg.norm(aout)*np.linalg.norm(exact)), 1e-300)
                    rows.append({
                        'layer': layer, 'position': pos, 'head': h, 'rank': rank,
                        'output_rel_l2': float(np.linalg.norm(aout - exact)/max(float(np.linalg.norm(exact)), 1e-300)),
                        'output_cosine': float((aout @ exact)/denom),
                        'logit_max_abs': float(np.max(np.abs(alogits[h] - logits[h]))),
                        'logit_rmse': float(np.sqrt(np.mean((alogits[h] - logits[h])**2))),
                        'prob_kl': float(np.sum(probs[h]*(np.log(np.maximum(probs[h], 1e-300)) - np.log(np.maximum(ap[h], 1e-300))))),
                        'key_explained_variance_train': float(np.mean(evk)),
                        'value_explained_variance_train': float(np.mean(evv)),
                        'fp16_bytes_per_position_layer_est': int((zk_bytes + zv_bytes)*2),
                        'q8_bytes_per_position_layer_est': int(zk_bytes + zv_bytes),
                    })
    grouped = {}
    for r in rows:
        grouped.setdefault(r['rank'], []).append(r)
    summary = []
    for rank, vals in sorted(grouped.items()):
        summary.append({
            'rank': rank,
            'cases': len(vals),
            'output_rel_l2_mean': float(np.mean([v['output_rel_l2'] for v in vals])),
            'output_rel_l2_p90': float(np.quantile([v['output_rel_l2'] for v in vals], 0.9)),
            'output_cosine_mean': float(np.mean([v['output_cosine'] for v in vals])),
            'logit_rmse_mean': float(np.mean([v['logit_rmse'] for v in vals])),
            'prob_kl_mean': float(np.mean([v['prob_kl'] for v in vals])),
            'prob_kl_p90': float(np.quantile([v['prob_kl'] for v in vals], 0.9)),
            'key_explained_variance_train_mean': float(np.mean([v['key_explained_variance_train'] for v in vals])),
            'value_explained_variance_train_mean': float(np.mean([v['value_explained_variance_train'] for v in vals])),
            'fp16_bytes_per_position_layer_est': vals[0]['fp16_bytes_per_position_layer_est'],
            'q8_bytes_per_position_layer_est': vals[0]['q8_bytes_per_position_layer_est'],
        })
    doc = {
        'schema': 'qwen4boom.lowrank-attention-kv-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'OPERATOR_SCREEN_NOT_DOWNSTREAM_QUALITY_PROOF',
        'positions': args.positions,
        'train_end': args.train_end,
        'boundary': 'PCA bases are fitted only on early keys/values and evaluated on late positions, so this tests limited temporal generalization but remains a same-corpus operator screen. It does not include quantization noise, runtime layout, downstream quality, retraining or the architectural problem that RoPE/attention projections are not natively low-rank compressed.',
        'summary': summary,
        'rows': rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'cases': len(rows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
