#!/usr/bin/env python3
import sys, os, glob, re, json, time
import numpy as np
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/fwhtkv')
import importlib.util
spec = importlib.util.spec_from_file_location('fv', '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/fwhtkv/fwht_validate.py')
fv = importlib.util.module_from_spec(spec); spec.loader.exec_module(fv)
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom-qsapacked-1797112337/runtime/boom_final/tools')
from inspect_qcap import iter_qcap

capdir = sys.argv[1] if len(sys.argv) > 1 else 'capA'
out = {'schema': 'qwen4boom.fwht-attention-gate.v1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'layers': {}}

def load(name, layer):
    f = os.path.join(capdir, f'{name}-{layer}.qcap')
    if not os.path.exists(f): return None, None
    recs = list(iter_qcap(f))
    return recs

layers = sorted({int(re.search(r'-(\d+)\.qcap$', p).group(1)) for p in glob.glob(os.path.join(capdir, 'attn_k-*.qcap'))})
for layer in layers[:3] + layers[-1:]:  # sample layers: first 3 + last for speed
    kr = load('attn_k', layer); vr = load('attn_v', layer); qr = load('attn_q', layer)
    if not (kr and vr and qr): print(f'layer {layer}: missing tensors'); continue
    # infer shapes from first record: ne = [dim, heads, ntok, ...] ggml order
    ne_k = kr[2]['ne'] if len(kr) > 2 else kr[0]['ne']
    dk, hk = ne_k[0], ne_k[1]
    print(f'layer {layer}: dim {dk} heads {hk} recs {len(kr)}')
    # concatenate positions: array shape (ne3,ne2,ne1,ne0) -> reshape [ntok, heads, dim]
    def cat_recs(recs, heads):
        rows = []
        for r in recs:
            a = r['array']
            dim = r['ne'][0]; h = r['ne'][1]; nt = r['ne'][2] if len(r['ne']) > 2 and r['ne'][2] > 0 else 1
            a = a.reshape(-1, h, dim)  # tokens order approximate
            rows.append(a)
        return np.concatenate(rows, 0)
    K = cat_recs(kr, hk); V = cat_recs(vr, hk); Q = cat_recs(qr, qr[0]['ne'][1] if qr else hk)
    n = min(len(K), len(Q), len(V))
    K, V, Q = K[:n], V[:n], Q[:n]
    res = {}
    for bits in (3, 4):
        # compress each [pos, head, 128] vector independently
        flatK = K.reshape(-1, dk); flatV = V.reshape(-1, dk)
        ik, sk = fv.encode(flatK, bits); Kr = fv.decode(ik, sk, bits).reshape(K.shape)
        iv, sv = fv.encode(flatV, bits); Vr = fv.decode(iv, sv, bits).reshape(V.shape)
        errK = (Kr - K).reshape(-1, dk); refK = K.reshape(-1, dk)
        froK = float((errK**2).sum()/(refK**2).sum())
        errV = (Vr - V).reshape(-1, dk); refV = V.reshape(-1, dk)
        froV = float((errV**2).sum()/(refV**2).sum())
        # attention output error for last queries, head 0..h-1 averaged, causal over all prior positions
        outs = []
        hq = Q.shape[1]
        gqa = hq // hk if hq % hk == 0 else 1
        ndec = min(12, n)
        for qi in range(n - ndec, n):
            for h in range(min(hq, 4)):
                kvh = h // gqa
                q = Q[qi, h]
                Ksub = K[:qi+1, kvh]; Krsub = Kr[:qi+1, kvh]
                inv_d = 1.0/np.sqrt(dk)
                la = (Ksub @ q)*inv_d; lb = (Krsub @ q)*inv_d
                wa = np.exp(la - la.max()); wa /= wa.sum()
                wb = np.exp(lb - lb.max()); wb /= wb.sum()
                oa = wa @ V[:qi+1, kvh]; ob = wb @ Vr[:qi+1, kvh]
                rel = float(np.sqrt(((oa-ob)**2).sum()/((oa**2).sum()+1e-12)))
                cosv = float(oa@ob/(np.linalg.norm(oa)*np.linalg.norm(ob)+1e-12))
                outs.append((rel, cosv))
        res[f'bits{bits}'] = {
          'K_relFroMSE': froK, 'V_relFroMSE': froV,
          'attnout_relL2_mean': float(np.mean([o[0] for o in outs])),
          'attnout_cos_mean': float(np.mean([o[1] for o in outs])),
          'attnout_relL2_p90': float(np.percentile([o[0] for o in outs], 90)),
        }
    out['layers'][str(layer)] = {'n_pos': int(n), 'dim': int(dk), 'kv_heads': int(hk), 'q_heads': int(Q.shape[1]), **res}
    print(f'layer {layer}: ' + ' '.join(f"b{b}: froK={res[f'bits{b}']['K_relFroMSE']:.4f} outL2={res[f'bits{b}']['attnout_relL2_mean']:.4f}/p90={res[f'bits{b}']['attnout_relL2_p90']:.4f} cos={res[f'bits{b}']['attnout_cos_mean']:.4f}" for b in (3,4)))
s = json.dumps(out, indent=1)
open('FWHT_ATTENTION_GATE.json', 'w').write(s)
import hashlib
print('sha256:', hashlib.sha256(s.encode()).hexdigest()[:16])
