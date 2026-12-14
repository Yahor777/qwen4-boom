#!/usr/bin/env python3
"""Oracle attention-concentration screen for runtime-captured production Q/K/V.

This is an upper-bound operator screen only: oracle top-k selection knows the exact
attention logits and therefore is strictly more favorable than any deployable index.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from captured_kvq_compressed_screen import qcap_records


def last_tensor(path):
    rec = qcap_records(path)[-1]
    n0, n1, n2, n3 = rec['ne']
    if n3 != 1:
        raise ValueError(f'unexpected rank in {path}: {rec["ne"]}')
    return rec['payload'].reshape((n2, n1, n0)).astype(np.float32, copy=False)


def analyze_layer(capdir, layer, positions, keep_values, tail):
    q = last_tensor(os.path.join(capdir, f'qsa_qcur-{layer}.qcap'))
    k = last_tensor(os.path.join(capdir, f'qsa_kcur-{layer}.qcap'))
    v = last_tensor(os.path.join(capdir, f'qsa_vcur-{layer}.qcap'))
    nt, hq, dim = q.shape
    ntkv, hkv, dimk = k.shape
    if ntkv != nt or dimk != dim or v.shape != k.shape or hq % hkv:
        raise ValueError(f'bad shapes layer{layer}: q{q.shape} k{k.shape} v{v.shape}')
    group = hq//hkv
    scale = 1.0/np.sqrt(float(dim))
    rows = []
    for pos in positions:
        pos = min(pos, nt - 1)
        # logits[head, token]
        logits = np.empty((hq, pos + 1), dtype=np.float32)
        full_out = np.empty((hq, dim), dtype=np.float64)
        for kvh in range(hkv):
            hs = slice(kvh*group, (kvh + 1)*group)
            lg = (k[:pos + 1, kvh, :].astype(np.float32) @ q[pos, hs, :].T.astype(np.float32))*scale
            logits[hs, :] = lg.T
        logits64 = logits.astype(np.float64)
        mx = logits64.max(axis=1, keepdims=True)
        ew = np.exp(logits64 - mx)
        den = ew.sum(axis=1, keepdims=True)
        probs = ew/den
        ent = -(probs*np.log(np.maximum(probs, 1e-300))).sum(axis=1)
        order = np.argsort(-probs, axis=1)
        for h in range(hq):
            kvh = h//group
            vv = v[:pos + 1, kvh, :].astype(np.float64)
            full = probs[h] @ vv
            row = {
                'layer': layer, 'position': int(pos), 'head': int(h),
                'entropy_nats': float(ent[h]),
                'top1_mass': float(probs[h, order[h, 0]]),
                'top16_mass': float(probs[h, order[h, :16]].sum()),
                'top64_mass': float(probs[h, order[h, :64]].sum()),
                'top256_mass': float(probs[h, order[h, :min(256, pos + 1)]].sum()),
                'last64_mass': float(probs[h, max(0, pos - 63):pos + 1].sum()),
                'oracle': {},
            }
            for keep in keep_values:
                keep = min(keep, pos + 1)
                selected = set(int(x) for x in order[h, :keep])
                # Include the causal tail as any deployable design would; this makes the
                # oracle even more favorable, never less.
                selected.update(range(max(0, pos - tail + 1), pos + 1))
                sel = np.array(sorted(selected), dtype=np.int64)
                mass = float(probs[h, sel].sum())
                # Renormalized truncated attention is the most favorable simple oracle.
                w = probs[h, sel]
                w = w/max(float(w.sum()), 1e-300)
                out = w @ vv[sel]
                num = float(out @ full)
                cosine = num/max(float(np.linalg.norm(out)*np.linalg.norm(full)), 1e-300)
                rel = float(np.linalg.norm(out - full)/max(float(np.linalg.norm(full)), 1e-300))
                row['oracle'][str(keep)] = {
                    'positions': int(len(sel)),
                    'mass_captured': mass,
                    'renorm_output_cosine': float(cosine),
                    'renorm_output_rel_l2': rel,
                    'position_ratio': float(len(sel)/(pos + 1)),
                }
            rows.append(row)
    return rows


def summarize(rows):
    out = {}
    groups = sorted(set((r['layer'], r['position']) for r in rows))
    for layer, pos in groups:
        sub = [r for r in rows if r['layer'] == layer and r['position'] == pos]
        item = {
            'cases': len(sub),
            'entropy_nats_mean': float(np.mean([r['entropy_nats'] for r in sub])),
            'top1_mass_mean': float(np.mean([r['top1_mass'] for r in sub])),
            'top16_mass_mean': float(np.mean([r['top16_mass'] for r in sub])),
            'top64_mass_mean': float(np.mean([r['top64_mass'] for r in sub])),
            'top256_mass_mean': float(np.mean([r['top256_mass'] for r in sub])),
            'last64_mass_mean': float(np.mean([r['last64_mass'] for r in sub])),
            'oracle': {},
        }
        for keep in sorted({k for r in sub for k in r['oracle']}, key=int):
            vals = [r['oracle'][keep] for r in sub if keep in r['oracle']]
            item['oracle'][keep] = {
                'mass_captured_mean': float(np.mean([x['mass_captured'] for x in vals])),
                'renorm_output_cosine_mean': float(np.mean([x['renorm_output_cosine'] for x in vals])),
                'renorm_output_rel_l2_mean': float(np.mean([x['renorm_output_rel_l2'] for x in vals])),
                'position_ratio_mean': float(np.mean([x['position_ratio'] for x in vals])),
            }
        out[f'layer{layer}_pos{pos}'] = item
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture_dir')
    ap.add_argument('output')
    ap.add_argument('--positions', type=int, nargs='+', default=[511, 1023, 1535, 2047])
    ap.add_argument('--keep', type=int, nargs='+', default=[64, 256, 512, 1024])
    ap.add_argument('--tail', type=int, default=64)
    args = ap.parse_args()
    paths = glob.glob(os.path.join(args.capture_dir, 'qsa_qcur-*.qcap'))
    layers = sorted(int(os.path.basename(p).split('-')[1].split('.')[0]) for p in paths)
    allrows = []
    for layer in layers:
        print('layer', layer, flush=True)
        allrows.extend(analyze_layer(args.capture_dir, layer, args.positions, args.keep, args.tail))
    doc = {
        'schema': 'qwen4boom.production-attention-oracle-concentration.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'PASS_ORACLE_UPPER_BOUND_NOT_DEPLOYABLE_QUALITY',
        'boundary': 'exact softmax/oracle top-k over one real q3d6 fallback runtime capture at ctx2048; oracle knows true logits, includes a causal tail, uses renormalized truncated attention, and is not a deployable compressed-retrieval or BF16-quality proof',
        'capture_dir': args.capture_dir,
        'layers': layers,
        'positions': args.positions,
        'tail_positions_always_included': args.tail,
        'summary': summarize(allrows),
        'rows': allrows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'rows': len(allrows), 'output': args.output}, sort_keys=True))


if __name__ == '__main__':
    main()
