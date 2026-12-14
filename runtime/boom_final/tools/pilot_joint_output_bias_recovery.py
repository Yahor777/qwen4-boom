#!/usr/bin/env python3
"""Jointly fit per-expert output biases for oracle dynamic channel truncation."""
import json
from pathlib import Path
import torch
torch.set_num_threads(10)
b=torch.load('/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt',map_location='cpu',weights_only=False)
nrows=4096;nexperts=64;x=b['x'][:nrows].float();ids=b['ids'][:nrows];router=b['router'].float();n=len(x)
perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));train_rows=perm[:int(n*.75)].sort().values;test_rows=perm[int(n*.75):].sort().values
probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
mass=torch.zeros(256)
for e in range(256):
 m=ids[train_rows]==e
 if m.any():mass[e]=sel[train_rows][m].sum()
used=[int(z) for z in torch.argsort(mass,descending=True) if mass[int(z)]>0 and f'{int(z)}_gate' in b['experts']][:nexperts]
pos={e:i for i,e in enumerate(used)};rr=[];re=[];rw=[]
for i in range(n):
 for j,e in enumerate(ids[i].tolist()):
  if e in pos:rr.append(i);re.append(pos[e]);rw.append(float(sel[i,j]))
rr=torch.tensor(rr);re=torch.tensor(re);rw=torch.tensor(rw);E=len(used)
# sparse incidence as dense row matrix: rows are tokens, cols compact experts
W=torch.zeros((n,E))
for i in range(len(rr)):
 # if duplicate impossible; token has each expert at most once
 W[rr[i],re[i]]=rw[i]
# full teacher and assignment hidden/oracle data
full=torch.zeros((n,2048));store=[]
print('prepare',flush=True)
for ei,e in enumerate(used):
 idx=(re==ei).nonzero().reshape(-1);g=b['experts'][f'{e}_gate'].float();u=b['experts'][f'{e}_up'].float();d=b['experts'][f'{e}_down'].float();xx=x[rr[idx]];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0)
 y=h@d.T;full.index_add_(0,rr[idx],rw[idx].unsqueeze(1)*y);store.append((idx,h,d,score))
 if ei%16==0:print('expert',ei,flush=True)
res={'schema':'qwen4boom.joint-output-bias-recovery.v1','status':'EXPERT_MIXTURE_ORACLE_TRUNCATION_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','rows':n,'experts':E,'results':{}}
for k in [128,256]:
 base=torch.zeros_like(full)
 for idx,h,d,score in store:
  picks=torch.argsort(score,descending=True,dim=1)[:,:k];hm=torch.zeros_like(h);hm.scatter_(1,picks,h.gather(1,picks));base.index_add_(0,rr[idx],rw[idx].unsqueeze(1)*(hm@d.T))
 residual=full-base
 train_mask=torch.zeros(n,dtype=torch.bool);train_mask[train_rows]=True;test_mask=torch.zeros(n,dtype=torch.bool);test_mask[test_rows]=True
 out={'raw_train_mean':float(((residual[train_rows]).norm(dim=1)/full[train_rows].norm(dim=1).clamp_min(1e-20)).mean()),'raw_test_mean':float(((residual[test_rows]).norm(dim=1)/full[test_rows].norm(dim=1).clamp_min(1e-20)).mean()),'ridges':{}}
 Wt=W[train_rows];Rt=residual[train_rows];A=Wt.T@Wt;B0=Wt.T@Rt
 for ridge in [1e-4,1e-3,1e-2,1e-1,1.0]:
  scale=A.diag().mean().clamp_min(1e-20);B=torch.linalg.solve(A+torch.eye(E)*(scale*ridge),B0)
  corr=W@B
  for label,rowsm in [('train',train_rows),('test',test_rows)]:
   err=(residual[rowsm]-corr[rowsm]).norm(dim=1)/full[rowsm].norm(dim=1).clamp_min(1e-20)
   out['ridges'][str(ridge)]=out['ridges'].get(str(ridge),{})|{label+'_mean':float(err.mean()),label+'_p90':float(torch.quantile(err,.9))}
 res['results'][f'k{k}']=out
 print(k,json.dumps(out),flush=True)
Path('/home/ubuntu/models/joint_output_bias_recovery_l10.json').write_text(json.dumps(res,indent=2)+'\n')
