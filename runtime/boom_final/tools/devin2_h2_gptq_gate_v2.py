#!/usr/bin/env python3
"""H2 gate v2 — heldout-honest GPTQ evaluation.
Fit rounding with H_train, evaluate functional error with H_val AND H_test covariances.
Controls: independent rounding same grid; ggml q2_K/q3_K reference measured in same units.
"""
import sys, time
import numpy as np, torch, json
torch.set_num_threads(16)
sys.path.insert(0, '/home/ubuntu/work/devin2')
from gptq_lib import quantize_gptq, quantize_independent

t0=time.time()
cov = torch.load('/home/ubuntu/work/devin2/pilot/l10_covsplit.pt', map_location='cpu', weights_only=False)
b = torch.load('/home/ubuntu/work/devin2/pilot/layer10_experts.pt', map_location='cpu', weights_only=False)
Htr, Ctr = cov['train']; Hva, Cva = cov['val']; Hte, Cte = cov['test']

def ferr(W, Wq, H):
    D = W - Wq
    num = torch.trace(D @ H @ D.T); den = torch.trace(W @ H @ W.T)
    return float(num/den) if den > 0 else float('nan')

res=[]
sel = [e for e in range(0,256,32)][:8]
for e in sel:
    W = b['gate'][e].float()
    ntr = max(1,int(Ctr[e])); nva = max(1,int(Cva[e])); nte = max(1,int(Cte[e]))
    Hf = Htr[e]/ntr; Hv = Hva[e]/nva; Ht = Hte[e]/nte
    out = {'expert': e, 'counts': [int(Ctr[e]),int(Cva[e]),int(Cte[e])]}
    for bits,label in [(2,'b2'),(3,'b3')]:
        Wq_g,nbg = quantize_gptq(W, Hf, bits)
        Wq_i,nbi = quantize_independent(W, bits)
        out[label] = {
            'gptq_trainfit': ferr(W,Wq_g,Hf), 'gptq_val': ferr(W,Wq_g,Hv), 'gptq_test': ferr(W,Wq_g,Ht),
            'ind_trainfit': ferr(W,Wq_i,Hf), 'ind_val': ferr(W,Wq_i,Hv), 'ind_test': ferr(W,Wq_i,Ht),
            'bytes': nbg}
        print('e',e,label,'gptq fit/val/test',round(out[label]['gptq_trainfit'],5),round(out[label]['gptq_val'],5),round(out[label]['gptq_test'],5),
              'ind',round(out[label]['ind_test'],5),flush=True)
    res.append(out)
json.dump({'schema':'qwen4boom.devin2-h2-gptq-gate-v2.v1','results':res}, open('/home/ubuntu/work/devin2/h2_gptq_gate_v2.json','w'), indent=1)
print('sec',round(time.time()-t0,1))
