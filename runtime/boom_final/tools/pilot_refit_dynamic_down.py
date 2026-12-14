#!/usr/bin/env python3
"""Refit expert down projections for oracle dynamic channel truncation."""
import argparse,json,time
from pathlib import Path
import torch

def act_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def parse():
 p=argparse.ArgumentParser();p.add_argument('bundle');p.add_argument('--rows',type=int,default=4096);p.add_argument('--experts',type=int,default=64);p.add_argument('--ks',default='64,128,256,384');p.add_argument('--ridge',type=float,default=1e-3);p.add_argument('--iters',type=int,default=1);p.add_argument('--device',default='cpu');p.add_argument('--out',required=True);return p.parse_args()
def main():
 args=parse();torch.manual_seed(991);dev=torch.device(args.device if args.device=='cpu' or torch.cuda.is_available() else 'cpu')
 bundle=torch.load(args.bundle,map_location='cpu',weights_only=False);x_cpu=bundle['x'][:args.rows].clone();ids_cpu=bundle['ids'][:args.rows].clone();router=bundle['router'].float();n=len(x_cpu)
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));train_rows=perm[:int(n*.75)].sort().values;test_rows=perm[int(n*.75):].sort().values
 probs=torch.softmax(x_cpu@router.T,1);sel=torch.gather(probs,1,ids_cpu);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 mass=torch.zeros(256)
 for e in range(256):
  m=ids_cpu[train_rows]==e
  if m.any():mass[e]=sel[train_rows][m].sum()
 chosen=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 experts=[]
 for e in chosen:experts.append((e,bundle['experts'][f'{e}_gate'].float(),bundle['experts'][f'{e}_up'].float(),bundle['experts'][f'{e}_down'].float()))
 layer_id=int(bundle.get('layer',10))
 del bundle
 rec_rows=[];rec_eidx=[];rec_w=[];pos={e:i for i,(e,_,_,_) in enumerate(experts)}
 for i in range(n):
  for j,e in enumerate(ids_cpu[i].tolist()):
   if e in pos:rec_rows.append(i);rec_eidx.append(pos[e]);rec_w.append(float(sel[i,j]))
 rec_rows=torch.tensor(rec_rows,dtype=torch.long);rec_eidx=torch.tensor(rec_eidx,dtype=torch.long);rec_w=torch.tensor(rec_w,dtype=torch.float32)
 x=x_cpu.to(dev);rr=rec_rows.to(dev);re=rec_eidx.to(dev);rw=rec_w.to(dev);train_mask=torch.isin(rec_rows,train_rows).to(dev);test_mask=torch.isin(rec_rows,test_rows).to(dev)
 G=[];U=[];D0=[];groups=[];M=len(rr);H=torch.empty((M,512),device=dev)
 for ei,(e,g,u,d) in enumerate(experts):
  G.append(g.to(dev));U.append(u.to(dev));D0.append(d.to(dev));idx=(re==ei).nonzero().reshape(-1);groups.append(idx);H[idx]=act_h(x[rr[idx]],g,u)
 D0=torch.stack(D0)
 print('prepared',{'rows':n,'assignments':M,'experts':len(experts),'device':str(dev)},flush=True)
 def mixture(trunc,dcube):
  rows_subset=test_rows;out=torch.zeros((len(rows_subset),x.shape[1]),device=dev);rowpos={int(r):j for j,r in enumerate(rows_subset.tolist())}
  with torch.no_grad():
   for ei,idx in enumerate(groups):
    ii=idx[test_mask[idx]]
    if not len(ii):continue
    rows=rr[ii];tgt=torch.tensor([rowpos[int(r)] for r in rows.tolist()],device=dev,dtype=torch.long);h=H[ii];w=rw[ii].unsqueeze(1)
    if trunc is None:hm=h
    else:hm=trunc[ii]
    out.index_add_(0,tgt,w*(hm@dcube[ei].T))
  return out
 full=mixture(None,D0);refn=full.norm(dim=1).clamp_min(1e-20)
 res={'schema':'qwen4boom.dynamic-down-refit-pilot.v1','status':'EXPERT_MIXTURE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':layer_id,'rows':n,'experts':len(experts),'ridge':args.ridge,'iters':args.iters,'results':{}}
 for k in [int(z) for z in args.ks.split(',')]:
  print('k',k,flush=True);masks=torch.zeros((M,512),device=dev)
  col=(D0*D0).mean(1) if D0.ndim==2 else (D0*D0).mean(1)
  # D0 shape experts x 2048 x 512: colnorm is mean over output rows, dimension 1
  col=(D0*D0).mean(1)
  score=(H*H)*col[re]
  idx=torch.argsort(score,descending=True,dim=1)[:,:k];masks.scatter_(1,idx,1.0);hm=H*masks
  raw=mixture(hm,D0);rawerr=(raw-full).norm(dim=1)/refn
  # refit every expert independently using only train rows, weighted least squares
  Dn=D0.clone()
  for ei,gidx in enumerate(groups):
   tr=gidx[train_mask[gidx]]
   if len(tr)<8:continue
   z=hm[tr]*rw[tr].unsqueeze(1);y=(H[tr]@D0[ei].T)*rw[tr].unsqueeze(1)
   a=z.T@z;scale=a.diag().mean().clamp_min(1e-20);a=a+torch.eye(512,device=dev)*(scale*args.ridge)
   b=z.T@y
   coef=torch.linalg.solve(a,b)
   Dn[ei]=coef.T
   if ei%16==0:print(' refit',ei,flush=True)
  ref=mixture(hm,Dn);referr=(ref-full).norm(dim=1)/refn
  # train diagnostic on train-only rows
  trainpred=torch.zeros_like(full)
  # not evaluated as a full row mixture for train yet; heldout is the meaningful generalization metric
  res['results'][f'k{k}']={'oracle_raw_test_mean':float(rawerr.mean().cpu()),'oracle_raw_test_p90':float(torch.quantile(rawerr,.9).cpu()),'down_refit_test_mean':float(referr.mean().cpu()),'down_refit_test_p90':float(torch.quantile(referr,.9).cpu()),'refit_delta_mean':float((rawerr-referr).mean().cpu())}
  print(k,res['results'][f'k{k}'],flush=True)
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
