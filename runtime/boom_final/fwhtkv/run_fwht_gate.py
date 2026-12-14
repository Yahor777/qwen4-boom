#!/usr/bin/env python3
"""Real-capture FWHT gate: per-layer indexer key/query selection + logit validation."""
import sys, os, json, time
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/fwhtkv')
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location('fv', '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/fwhtkv/fwht_validate.py')
fv = importlib.util.module_from_spec(spec); spec.loader.exec_module(fv)

tdir = sys.argv[1] if len(sys.argv) > 1 else 'tensors'
out = {'schema': 'qwen4boom.fwht-real-gate.v1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
       'data': 'PRODUCTION denseC-noNextn real indexer capture, CPU decode, prompt ~= technical mixed text',
       'layers': {}}
import glob, re
kfiles = sorted(glob.glob(os.path.join(tdir, 'keys-*.npy')), key=lambda p: int(re.search(r'-(\d+)\.', p).group(1)))
for kf in kfiles:
    layer = int(re.search(r'-(\d+)\.', kf).group(1))
    K = np.load(kf).astype(np.float32)
    qf = kf.replace('keys-', 'queries-')
    if not os.path.exists(qf):
        print(f'layer {layer}: no queries, skip'); continue
    Q = np.load(qf).astype(np.float32)
    # align: use last min(nq, nk) positions; decode-time queries are the trailing rows
    n = min(len(K), len(Q))
    # multi-head flatten check: if dim % 128 != 0 or dim is heads*128, fwht per-128 blocks still valid per reshape
    layerres = {}
    for bits in (3, 4):
        idx, scale = fv.encode(K, bits)
        Kr = fv.decode(idx, scale, bits)
        err = Kr - K
        relfro = float((err**2).sum() / (K**2).sum())
        cos = float((((K*Kr).sum(-1))/(np.linalg.norm(K,axis=1)*np.linalg.norm(Kr,axis=1)+1e-12)).mean())
        # validation with QSA reference scoring: relu(q_h.k) summed over heads, 1/sqrt(dim)
        res_q = []
        ndec = min(16, n)
        dk = K.shape[-1]
        nheads = Q.shape[-1] // dk if Q.shape[-1] % dk == 0 and Q.shape[-1] != dk else 1
        inv_d = 1.0/np.sqrt(dk)
        for qi in range(n - ndec, n):
            qrow = Q[qi]
            Ksub = K[:qi+1]; Krsub = Kr[:qi+1]
            if nheads > 1:
                qh = qrow.reshape(nheads, dk)  # [h, d]
                ref = np.maximum(Ksub @ qh.T, 0.0).sum(-1) * inv_d   # [pos] sum over heads of relu
                new = np.maximum(Krsub @ qh.T, 0.0).sum(-1) * inv_d
            else:
                ref = (Ksub @ qrow) * inv_d; new = (Krsub @ qrow) * inv_d
            lerr = np.abs(new - ref)
            k = min(2048, len(ref))
            ta = np.argpartition(-ref, k-1)[:k]; tb = np.argpartition(-new, k-1)[:k]
            ov = len(set(ta.tolist()) & set(tb.tolist())) / k
            res_q.append({'pos': qi, 'logit_err_meanabs': float(lerr.mean()), 'logit_err_p99': float(np.percentile(lerr, 99)),
                          'ref_std': float(ref.std()), 'overlap': float(ov)})
        layerres[f'bits{bits}'] = {
          'vector_relFroMSE': relfro, 'vector_cosmean': cos,
          'decode_queries': res_q,
          'overlap_mean': float(np.mean([r['overlap'] for r in res_q])),
          'overlap_min': float(np.min([r['overlap'] for r in res_q])),
          'err_over_refstd_mean': float(np.mean([r['logit_err_meanabs']/(r['ref_std']+1e-12) for r in res_q])),
        }
    out['layers'][str(layer)] = {
      'n_positions': int(n), 'key_dim': int(K.shape[-1]), 'q_dim': int(Q.shape[-1]), 'n_heads_inferred': int(Q.shape[-1]//K.shape[-1]) if Q.shape[-1] % K.shape[-1] == 0 else -1,
      **layerres,
    }
    print(f'layer {layer}: n={n} dim={K.shape[-1]} ' + ' '.join(
        f"b{b}: fro={layerres[f'bits{b}']['vector_relFroMSE']:.4f} cos={layerres[f'bits{b}']['vector_cosmean']:.4f} ov={layerres[f'bits{b}']['overlap_mean']:.4f}/{layerres[f'bits{b}']['overlap_min']:.4f} err/ref={layerres[f'bits{b}']['err_over_refstd_mean']:.3f}" for b in (3,4)))
s = json.dumps(out, indent=1)
open(os.path.join(tdir, '..', 'FWHT_REAL_GATE.json'), 'w').write(s)
import hashlib
print('sha256:', hashlib.sha256(s.encode()).hexdigest())
