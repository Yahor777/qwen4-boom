#!/usr/bin/env python3
"""Extract indexer_k/indexer_q qcap captures to npy, run fwht validation."""
import sys, os, glob, re, json
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/tools')
import numpy as np
from inspect_qcap import iter_qcap

capdir = sys.argv[1] if len(sys.argv) > 1 else 'cap'
outdir = sys.argv[2] if len(sys.argv) > 2 else 'tensors'
os.makedirs(outdir, exist_ok=True)

for layerfile in sorted(glob.glob(os.path.join(capdir, 'indexer_k_raw-*.qcap')) + [p for p in glob.glob(os.path.join(capdir, 'indexer_k-*.qcap'))]):
    layer = int(re.search(r'-(\d+)\.qcap$', layerfile).group(1))
    recs = list(iter_qcap(layerfile))
    keys = []
    for r in recs:
        arr = r['array'].reshape(-1, r['array'].shape[-1])
        keys.append(arr)
    K = np.concatenate(keys, 0)
    tag = 'keysraw' if 'k_raw' in layerfile else 'keys'
    np.save(os.path.join(outdir, f'{tag}-{layer}.npy'), K)
    print(f'layer {layer}: keys shape {K.shape} records {len(recs)}')

for layerfile in sorted(glob.glob(os.path.join(capdir, 'indexer_q-*.qcap'))):
    layer = int(re.search(r'-(\d+)\.qcap$', layerfile).group(1))
    recs = list(iter_qcap(layerfile))
    qs = []
    for r in recs:
        a = r['array']  # shape (..., nheads, dim) or flat
        dim = a.shape[-1]
        nh = a.shape[-2] if a.ndim >= 2 else 1
        npos = a.size // (dim * nh)
        qs.append(a.reshape(npos, nh * dim))
    Q = np.concatenate(qs, 0)
    np.save(os.path.join(outdir, f'queries-{layer}.npy'), Q)
    print(f'layer {layer}: queries shape {Q.shape} records {len(recs)}')
print('done')
