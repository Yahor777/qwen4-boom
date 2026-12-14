#!/usr/bin/env python3
"""Measure whether previous-token exact channel sets predict current dynamic channels."""
import json
from pathlib import Path
import torch
b=torch.load('/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt',map_location='cpu',weights_only=False)
x=b['x'][:8192].float();ids=b['ids'][:8192];router=b['router'].float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
# choose hot experts as before
mass=torch.zeros(256)
for e in range(256):
 m=ids==e
 if m.any():mass[e]=sel[m].sum()
used=[int(z) for z in torch.argsort(mass,descending=True)[:64] if mass[int(z)]>0]
res={'schema':'qwen4boom.temporal-channel-correlation.v1','status':'TEACHER_ACTIVATION_ORDERING_DIAGNOSTIC_NOT_RUNTIME_PROOF','rows':len(x),'experts':len(used),'results':{}}
for k in [64,128,256,384]:
 overlaps=[];cover=[];oraclecov=[];pairs=0;repeat_rows=0
 for e in used:
  g=b['experts'][f'{e}_gate'].float();u=b['experts'][f'{e}_up'].float();d=b['experts'][f'{e}_down'].float();col=(d*d).mean(0)
  positions=(ids==e).any(1).nonzero().reshape(-1).tolist()
  poset=set(positions)
  for i in positions:
   if i>0 and (i-1) in poset:
    xx=x[[i-1,i]];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);score=(h*h)*col.unsqueeze(0)
    prev=torch.argsort(score[0],descending=True)[:k];cur=torch.argsort(score[1],descending=True)[:k]
    ps=set(prev.tolist());cs=set(cur.tolist());overlaps.append(len(ps&cs)/k)
    cover.append(float(score[1,prev].sum()/score[1].sum().clamp_min(1e-20)))
    oraclecov.append(float(score[1,cur].sum()/score[1].sum().clamp_min(1e-20)))
    pairs+=1
  repeat_rows+=sum(1 for i in positions if i>0 and (i-1) in poset)
 res['results'][f'k{k}']={'repeat_expert_pairs':pairs,'topk_overlap_mean':float(torch.tensor(overlaps).mean()) if overlaps else 0,'prev_oracle_mass_coverage':float(torch.tensor(cover).mean()) if cover else 0,'current_oracle_mass_coverage':float(torch.tensor(oraclecov).mean()) if oraclecov else 0}
print(json.dumps(res,indent=2))
Path('/home/ubuntu/models/temporal_channel_correlation_l10.json').write_text(json.dumps(res,indent=2)+'\n')
