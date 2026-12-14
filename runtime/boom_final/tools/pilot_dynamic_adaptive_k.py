#!/usr/bin/env python3
"""Measure oracle adaptive channel count from per-token score-mass thresholds."""
import json
from pathlib import Path
import torch
b=torch.load('/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt',map_location='cpu',weights_only=False)
nrows=2048;nexperts=48;x=b['x'][:nrows].float();ids=b['ids'][:nrows];router=b['router'].float();n=len(x)
perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));test_rows=perm[int(n*.75):].sort().values
probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
mass=torch.zeros(256)
for e in range(256):
 m=ids==e
 if m.any():mass[e]=sel[m].sum()
used=[int(z) for z in torch.argsort(mass,descending=True) if mass[int(z)]>0 and f'{int(z)}_gate' in b['experts']][:nexperts]
pos={e:i for i,e in enumerate(used)};rows=[];re=[];rw=[]
for i in range(n):
 for j,e in enumerate(ids[i].tolist()):
  if e in pos:rows.append(i);re.append(pos[e]);rw.append(float(sel[i,j]))
rr=torch.tensor(rows);re=torch.tensor(re);rw=torch.tensor(rw);test_mask=torch.isin(rr,test_rows)
full=torch.zeros((len(test_rows),2048));rowpos={int(r):j for j,r in enumerate(test_rows.tolist())};data=[]
print('preparing',flush=True)
for ei,e in enumerate(used):
 idx=(re==ei).nonzero().reshape(-1);g=b['experts'][f'{e}_gate'].float();u=b['experts'][f'{e}_up'].float();d=b['experts'][f'{e}_down'].float();col=(d*d).mean(0);xx=x[rr[idx]];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);score=(h*h)*col.unsqueeze(0);data.append((idx,h,d,score))
 ii=idx[test_mask[idx]]
 if len(ii):
  # locate local positions of ii inside idx
  mp={int(v):z for z,v in enumerate(idx.tolist())};loc=torch.tensor([mp[int(v)] for v in ii.tolist()])
  tgt=torch.tensor([rowpos[int(r)] for r in rr[ii].tolist()]);full.index_add_(0,tgt,rw[ii].unsqueeze(1)*(h[loc]@d.T))
 if ei%12==0:print('expert',ei,flush=True)
refn=full.norm(dim=1).clamp_min(1e-20)
res={'schema':'qwen4boom.dynamic-adaptive-k-oracle.v1','status':'EXACT_ORACLE_MIXTURE_DIAGNOSTIC_NOT_RUNTIME_PROOF','rows':nrows,'experts':len(used),'results':{}}
for tau in [0.7,0.8,0.9,0.95,0.98]:
 out=torch.zeros_like(full);ks=[]
 for idx,h,d,score in data:
  ii=idx[test_mask[idx]]
  if not len(ii):continue
  mp={int(v):z for z,v in enumerate(idx.tolist())};loc=torch.tensor([mp[int(v)] for v in ii.tolist()]);hh=h[loc];ss=score[loc];order=torch.argsort(ss,descending=True,dim=1);sorted_score=torch.gather(ss,1,order);frac=sorted_score.cumsum(1)/ss.sum(1,keepdim=True).clamp_min(1e-20);need=(frac<tau).sum(1)+1;need=need.clamp(max=512);hm=torch.zeros_like(hh)
  for z in range(len(loc)):hm[z,order[z,:need[z]]]=hh[z,order[z,:need[z]]]
  tgt=torch.tensor([rowpos[int(r)] for r in rr[ii].tolist()]);out.index_add_(0,tgt,rw[ii].unsqueeze(1)*(hm@d.T));ks += need.float().cpu().tolist()
 err=(out-full).norm(dim=1)/refn;kt=torch.tensor(ks)
 res['results'][f'tau{tau}']={'mixture_rel_mean':float(err.mean()),'mixture_rel_p90':float(torch.quantile(err,.9)),'k_mean':float(kt.mean()),'k_p90':float(torch.quantile(kt,.9))}
 print(tau,res['results'][f'tau{tau}'],flush=True)
Path('/home/ubuntu/models/dynamic_adaptive_k_l10.json').write_text(json.dumps(res,indent=2)+'\n')
