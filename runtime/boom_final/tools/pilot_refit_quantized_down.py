#!/usr/bin/env python3
"""Refit fixed quantized expert down projections against BF16 teacher activations."""
import sys,json
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize
HID=2048;INTER=512
def bf16_arr(raw):
 u=np.asarray(raw).view(np.uint16).astype(np.uint32)<<16;return u.view(np.float32)
def tensors(path):
 r=GGUFReader(path);return {t.name:t for t in r.tensors}
def deq(t,raw):return bf16_arr(raw) if t.tensor_type.name=='BF16' else dequantize(raw,t.tensor_type)
def load_expert(ts,layer,e):
 if f'blk.{layer}.ffn_gate_up_exps.weight' in ts:
  t=ts[f'blk.{layer}.ffn_gate_up_exps.weight'];gu=torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32);td=ts[f'blk.{layer}.ffn_down_exps.weight'];d=torch.tensor(deq(td,np.asarray(td.data[e])),dtype=torch.float32)
  return gu[:INTER],gu[INTER:],d
 return tuple(torch.tensor(deq(ts[f'blk.{layer}.ffn_{kind}_exps.weight'],np.asarray(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e])),dtype=torch.float32) for kind in ['gate','up','down'])
def act_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
torch.set_num_threads(10)
layer=10;nrows=4096;nexperts=48;ridges=[1e-3,1e-2,1e-1,1.0,10.0]
bundle=torch.load('/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt',map_location='cpu',weights_only=False)
x=bundle['x'][:nrows].float();ids=bundle['ids'][:nrows];router=bundle['router'].float();n=len(x)
perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));train_rows=perm[:int(n*.75)].sort().values;test_rows=perm[int(n*.75):].sort().values
probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
mass=torch.zeros(256)
for e in range(256):
 m=(ids[train_rows]==e)
 if m.any():mass[e]=sel[train_rows][m].sum()
chosen=[int(z) for z in torch.argsort(mass,descending=True) if mass[int(z)]>0 and f"{int(z)}_gate" in bundle["experts"]][:nexperts]
tsq=tensors('/home/ubuntu/models/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf')
pos={e:i for i,e in enumerate(chosen)};rec_rows=[];rec_e=[];rec_w=[]
for i in range(n):
 for j,e in enumerate(ids[i].tolist()):
  if e in pos:rec_rows.append(i);rec_e.append(pos[e]);rec_w.append(float(sel[i,j]))
rr=torch.tensor(rec_rows);re=torch.tensor(rec_e);rw=torch.tensor(rec_w);train_mask=torch.isin(rr,train_rows);test_mask=torch.isin(rr,test_rows)
E=len(chosen);M=len(rr);H0=torch.empty((M,INTER));HQ=torch.empty((M,INTER));D0=[];DQ=[];groups=[]
print('loading',E,flush=True)
for ei,e in enumerate(chosen):
 g0=bundle['experts'][f'{e}_gate'].float();u0=bundle['experts'][f'{e}_up'].float();d0=bundle['experts'][f'{e}_down'].float();gq,uq,dq=load_expert(tsq,layer,e)
 idx=(re==ei).nonzero().reshape(-1);groups.append(idx);xx=x[rr[idx]];H0[idx]=act_h(xx,g0,u0);HQ[idx]=act_h(xx,gq,uq);D0.append(d0);DQ.append(dq)
 if ei%12==0:print('loaded',ei,flush=True)
D0=torch.stack(D0);DQ=torch.stack(DQ)
def mixture(hlist,dcube,mask):
 rows_subset=test_rows if mask=='test' else train_rows;out=torch.zeros((len(rows_subset),HID));rowpos={int(r):j for j,r in enumerate(rows_subset.tolist())};maskv=test_mask if mask=='test' else train_mask
 for ei,idx in enumerate(groups):
  ii=idx[maskv[idx]]
  if not len(ii):continue
  rows=rr[ii];tgt=torch.tensor([rowpos[int(r)] for r in rows.tolist()],dtype=torch.long);w=rw[ii].unsqueeze(1)
  out.index_add_(0,tgt,w*(hlist[ii]@dcube[ei].T))
 return out
full_teacher=mixture(H0,D0,'test');qbase=mixture(HQ,DQ,'test');refn=full_teacher.norm(dim=1).clamp_min(1e-20)
def rel(a,b):return ((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)).mean()
res={'schema':'qwen4boom.quantized-down-refit-pilot.v1','status':'EXPERT_MIXTURE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':layer,'rows':n,'experts':E,'q3_baseline_test_mean':float(rel(qbase,full_teacher)),'ridges':{}}
print('baseline',res['q3_baseline_test_mean'],flush=True)
# concatenate per-expert independent ridge solutions
for ridge in ridges:
 dn=DQ.clone()
 for ei,idx in enumerate(groups):
  tr=idx[train_mask[idx]]
  if len(tr)<8:continue
  z=HQ[tr]*rw[tr].unsqueeze(1);y=(H0[tr]@D0[ei].T)*rw[tr].unsqueeze(1)
  a=z.T@z;scale=a.diag().mean().clamp_min(1e-20);a+=torch.eye(INTER)*(scale*ridge);coef=torch.linalg.solve(a,z.T@y);dn[ei]=coef.T
 qref=mixture(HQ,dn,'test');err=(qref-full_teacher).norm(dim=1)/refn
 # diagnostic train mixture reference, recompute full teacher train baseline for error numerator ratio
 fulltr=mixture(H0,D0,'train');qtr=mixture(HQ,dn,'train');reft=fulltr.norm(dim=1).clamp_min(1e-20);etr=(qtr-fulltr).norm(dim=1)/reft
 res['ridges'][str(ridge)]={'test_mean':float(err.mean()),'test_p90':float(torch.quantile(err,.9)),'train_mean':float(etr.mean())}
 print(ridge,res['ridges'][str(ridge)],flush=True)
Path('/home/ubuntu/models/quant_down_refit_l10.json').write_text(json.dumps(res,indent=2)+'\n')
