#!/usr/bin/env python3
"""Per-expert input covariance accumulators from capture (for activation-aware rounding).
H_e = sum over rows routed to e of x x^T, plus row counts. Train rows only.
"""
import sys, os, json
import numpy as np, torch
torch.set_num_threads(8)
from devin2_parse_capture import parse_xfile

def build(layer):
    t0 = __import__('time').time()
    CAP = '/home/ubuntu/work/devin2/capture'
    tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
    H = torch.zeros(256, 2048, 2048, dtype=torch.float32)
    cnt = torch.zeros(256, dtype=torch.int64)
    for ddir in sorted(os.listdir(CAP)):
        if tm.get(ddir, {}).get('split') != 'train': continue
        p = f'{CAP}/{ddir}'
        if not os.path.exists(f'{p}/done'): continue
        recs = parse_xfile(f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin')
        X = np.concatenate([np.array(r[0], dtype=np.float32) for r in recs], 0)
        I = np.concatenate([np.array(r[1], dtype=np.int32) for r in recs], 0)
        if len(X) != len(I):
            raise ValueError(f'capture row mismatch in {p} layer {layer}: x={len(X)} ids={len(I)}')
        Xt = torch.from_numpy(X)
        for e in range(256):
            rows = np.unique(np.where((I == e).any(axis=1))[0])
            # note: x is same across slots; count row once per expert even if multiple slots (impossible; ids unique per row)
            if len(rows) == 0: continue
            xr = Xt[torch.from_numpy(rows)]
            H[e] += xr.T @ xr
            cnt[e] += len(rows)
    out = f'/home/ubuntu/work/devin2/pilot/l{layer}_cov.pt'
    torch.save({'H': H, 'cnt': cnt}, out)
    print('layer', layer, 'done sec', round(__import__('time').time()-t0,1), 'min count', int(cnt.min()), 'max', int(cnt.max()), flush=True)

if __name__ == '__main__':
    build(int(sys.argv[1]))
