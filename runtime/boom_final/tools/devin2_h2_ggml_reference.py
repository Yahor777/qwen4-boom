#!/usr/bin/env python3
"""ggml q2_K/q3_K/q4_K reference in same units as GPTQ gate: per-expert gate-matrix
input-weighted error tr(DHD^T)/tr(WHW^T) on val/test covariances + exact bytes."""
import sys, numpy as np, torch, json, os
torch.set_num_threads(8)
cov = torch.load('/home/ubuntu/work/devin2/pilot/l10_covsplit.pt', map_location='cpu', weights_only=False)
b = torch.load('/home/ubuntu/work/devin2/pilot/layer10_experts.pt', map_location='cpu', weights_only=False)
Htr, Ctr = cov['train']; Hva, Cva = cov['val']; Hte, Cte = cov['test']
def ferr(W, Wq, H):
    D = W - Wq
    num = torch.trace(D @ H @ D.T); den = torch.trace(W @ H @ W.T)
    return float(num/den) if den > 0 else float('nan')
sel = [e for e in range(0,256,32)][:8]
res=[]
for typ in ['q2_K','q3_K','q4_K']:
    dq = np.memmap(f'/home/ubuntu/work/devin2/pilot/l10/gate_{typ}.dequant.f32', dtype=np.float32, mode='r', shape=(256,512,2048))
    pbytes = os.path.getsize(f'/home/ubuntu/work/devin2/pilot/l10/gate_{typ}.packed')//256
    for e in sel:
        W = b['gate'][e].float()
        Wq = torch.from_numpy(np.array(dq[e]))
        nva=max(1,int(Cva[e])); nte=max(1,int(Cte[e]))
        Hv=Hva[e]/nva; Ht=Hte[e]/nte
        res.append({'expert':e,'recipe':typ,'val':ferr(W,Wq,Hv),'test':ferr(W,Wq,Ht),'bytes_per_expert_matrix':int(pbytes)})
        print(typ,'e',e,'val',round(res[-1]['val'],5),'test',round(res[-1]['test'],5),'bytes',pbytes,flush=True)
json.dump({'schema':'qwen4boom.devin2-h2-ggml-reference.v1','results':res}, open('/home/ubuntu/work/devin2/h2_ggml_reference.json','w'), indent=1)
