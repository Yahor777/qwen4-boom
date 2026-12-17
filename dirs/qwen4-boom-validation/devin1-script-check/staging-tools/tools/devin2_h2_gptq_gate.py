#!/usr/bin/env python3
"""H2 gate: GPTQ error-compensated rounding vs independent rounding vs ggml q2_K/q3_K,
activation-weighted functional error on captured expert inputs, exact byte comparison.
Pilot: layer10, 8 experts, gate projection (worst-case majority byte class)."""
import sys, time
import numpy as np, torch, json, os
torch.set_num_threads(16)
sys.path.insert(0, '/home/ubuntu/work/devin2')
from gptq_lib import quantize_gptq, quantize_independent

t0 = time.time()
cov = torch.load('/home/ubuntu/work/devin2/pilot/l10_cov.pt', map_location='cpu', weights_only=False)
b = torch.load('/home/ubuntu/work/devin2/pilot/layer10_experts.pt', map_location='cpu', weights_only=False)
H = cov['H']; cnt = cov['cnt']
res = []
sel = [e for e in range(0, 256, 32)][:8]
for e in sel:
    W = b['gate'][e].float()  # [512,2048]
    He = H[e] / max(1, int(cnt[e]))
    xcov_scale = float(torch.diagonal(He).mean())
    out = {'expert': e, 'count': int(cnt[e])}
    for bits, label in [(2, 'b2'), (3, 'b3'), (4, 'b4')]:
        Wq_g, nb_g = quantize_gptq(W, He, bits)
        Wq_i, nb_i = quantize_independent(W, bits)
        # activation-weighted rel error: tr(DH D^T)/tr(WH W^T)
        def ferr(Wq):
            D = W - Wq
            num = torch.trace(D @ He @ D.T)
            den = torch.trace(W @ He @ W.T)
            return float(num/den)
        out[label] = {'gptq': ferr(Wq_g), 'ind': ferr(Wq_i), 'gptq_bytes': nb_g, 'ind_bytes': nb_i}
        print('e', e, label, 'gptq', round(out[label]['gptq'],5), 'ind', round(out[label]['ind'],5), flush=True)
    res.append(out)
json.dump({'schema':'qwen4boom.devin2-h2-gptq-gate.v1','results':res,'note':'uniform affine per-row grid; bytes=bits/8*w+4B/row; compare vs ggml q2_K/q3_K functional numbers from controlled pilot'}, open('/home/ubuntu/work/devin2/h2_gptq_gate.json','w'), indent=1)
print('sec', round(time.time()-t0,1))
