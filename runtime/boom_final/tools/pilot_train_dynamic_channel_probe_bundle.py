#!/usr/bin/env python3
"""Train shared-input low-rank probes that predict dynamic expert channel importance.

Research diagnostic only: evaluates exact selected-channel computation using predicted
channel sets, but does not implement a deployable packed/runtime format.
"""
import argparse,json,time
from pathlib import Path
import torch

def parse_args():
 p=argparse.ArgumentParser()
 p.add_argument('bundle');p.add_argument('--rows',type=int,default=8192);p.add_argument('--experts',type=int,default=64)
 p.add_argument('--rank',type=int,default=32);p.add_argument('--epochs',type=int,default=300);p.add_argument('--lr',type=float,default=0.003)
 p.add_argument('--device',default='cuda');p.add_argument('--aux-mse',type=float,default=1.0);p.add_argument('--seed',type=int,default=991)
 p.add_argument('--out',required=True);p.add_argument('--checkpoint',default='')
 return p.parse_args()

def act_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 args=parse_args();torch.manual_seed(args.seed);dev=torch.device(args.device if args.device=='cpu' or torch.cuda.is_available() else 'cpu')
 bundle=torch.load(args.bundle,map_location='cpu',weights_only=False);layer=int(bundle['layer'])
 x_cpu=bundle['x'][:args.rows].clone();ids_cpu=bundle['ids'][:args.rows].clone();router=bundle['router'].float()
 n=len(x_cpu);perm=torch.randperm(n,generator=torch.Generator().manual_seed(args.seed));train_rows=perm[:int(n*.75)].sort().values;test_rows=perm[int(n*.75):].sort().values
 # reproduce train-only router-mass expert selection used by the bundle, then keep first N in bundle order
 probs=torch.softmax(x_cpu@router.T,1);sel=torch.gather(probs,1,ids_cpu);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 mass=torch.zeros(256)
 for e in range(256):
  m=ids_cpu[train_rows]==e
  if m.any():mass[e]=sel[train_rows][m].sum()
 chosen=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 experts=[]
 for e in chosen:
  mats=[]
  for kind in ['gate','up','down']:mats.append(bundle['experts'][f'{e}_{kind}'].float())
  experts.append((e,*mats))
 del bundle
 # Build assignment records once. Each expert appears at most once per row in top8.
 rec_rows=[];rec_eidx=[];rec_w=[]
 maps=[{} for _ in experts]
 for i in range(n):
  for j,e in enumerate(ids_cpu[i].tolist()):
   if e in chosen:
    ei=chosen.index(e);rec_rows.append(i);rec_eidx.append(ei);rec_w.append(float(sel[i,j]));maps[ei].setdefault(i,len(rec_rows)-1)
 # The map above is not reliable if duplicate rows; use masks below for grouping instead.
 rec_rows=torch.tensor(rec_rows,dtype=torch.long);rec_eidx=torch.tensor(rec_eidx,dtype=torch.long);rec_w=torch.tensor(rec_w,dtype=torch.float32)
 x=x_cpu.to(dev);ids=ids_cpu.to(dev);rec_rows_d=rec_rows.to(dev);rec_eidx_d=rec_eidx.to(dev);rec_w_d=rec_w.to(dev)
 train_mask=torch.isin(rec_rows,train_rows).to(dev);test_mask=torch.isin(rec_rows,test_rows).to(dev)
 # Load expert tensors and exact-cache hidden/output contributions.
 G=[];U=[];D=[];colnorm=[]
 for e,g,u,d in experts:G.append(g.to(dev));U.append(u.to(dev));D.append(d.to(dev));colnorm.append((d*d).mean(0).to(dev))
 colnorm=torch.stack(colnorm)
 xr=x[rec_rows_d]
 H=torch.empty((len(rec_rows_d),512),device=dev);Y=torch.empty((len(rec_rows_d),x.shape[1]),device=dev)
 groups=[]
 for ei,(e,g,u,d) in enumerate(experts):
  mask=rec_eidx_d==ei;idx=mask.nonzero().reshape(-1);groups.append(idx)
  xx=x[rec_rows_d[idx]];h=act_h(xx,G[ei],U[ei]);H[idx]=h;Y[idx]=h@D[ei].T
 print('prepared',{'rows':n,'assignments':len(rec_rows),'experts':len(experts),'device':str(dev)},flush=True)
 # Shared input PCA initialization from train rows only.
 xin=x[train_rows.to(dev)];mean=xin.mean(0,keepdim=True);xc=xin-mean;cov=xc.T@xc/len(xc);evecs=torch.linalg.eigh(cov).eigenvectors.flip(-1)
 B=torch.nn.Parameter(evecs[:,:args.rank].T.clone())
 Pg=torch.nn.ParameterList();Pu=torch.nn.ParameterList()
 with torch.no_grad():
  z=(x-mean)@B.T
  for ei,idx in enumerate(groups):
   tr=idx[train_mask[idx]];zz=z[rec_rows_d[tr]]
   lam=1e-3*torch.trace(zz.T@zz)/zz.shape[1]
   xx=x[rec_rows_d[tr]];tg=xx@G[ei].T
   cg=torch.linalg.solve(zz.T@zz+lam*torch.eye(args.rank,device=dev),zz.T@tg).T
   tu=xx@U[ei].T
   cu=torch.linalg.solve(zz.T@zz+lam*torch.eye(args.rank,device=dev),zz.T@tu).T
   Pg.append(torch.nn.Parameter(cg.clone()));Pu.append(torch.nn.Parameter(cu.clone()))
 params=[B,*Pg.parameters(),*Pu.parameters()]
 opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-5)
 hist=[];t0=time.time()
 for ep in range(1,args.epochs+1):
  opt.zero_grad(set_to_none=True);losses=[]
  zall=(x-mean)@B.T
  for ei,idx in enumerate(groups):
   tr=idx[train_mask[idx]]
   if len(tr)<8:continue
   zz=zall[rec_rows_d[tr]];hp=torch.nn.functional.silu(zz@Pg[ei].T)*(zz@Pu[ei].T)
   target=H[tr];num=((hp-target)**2).mean();den=(target*target).mean().clamp_min(1e-20);losses.append(num/den)
  loss=torch.stack(losses).mean()*args.aux_mse
  loss.backward();opt.step()
  if ep in (1,10,50,100,150,200,250,300,400) or ep==args.epochs:
   with torch.no_grad():
    zall=(x-mean)@B.T;hprels=[];nm=[]
    for ei,idx in enumerate(groups):
     zz=zall[rec_rows_d[idx]];hp=torch.nn.functional.silu(zz@Pg[ei].T)*(zz@Pu[ei].T)
     hprels.append((hp-H[idx]).norm(dim=1).mean()/H[idx].norm(dim=1).mean().clamp_min(1e-20))
    hist.append({'epoch':ep,'train_loss':float(loss.detach().cpu()),'hidden_rel_all':float(torch.stack(hprels).mean().cpu()),'elapsed':time.time()-t0});print(hist[-1],flush=True)
 # Train-only static aggregate channel scores for control.
 static_scores=torch.zeros((len(experts),512),device=dev)
 with torch.no_grad():
  for ei,idx in enumerate(groups):
   tr=idx[train_mask[idx]]
   if len(tr):static_scores[ei]=((H[tr]*H[tr])*colnorm[ei].unsqueeze(0)).mean(0)
 # Exact selected-channel evaluation on heldout rows only.
 def eval_sets(score_source,ks=(64,128,256,384),rows_subset=test_rows):
  rowset=set(rows_subset.tolist());out={}
  full=torch.zeros((len(rows_subset),x.shape[1]),device=dev);truncs={k:torch.zeros_like(full) for k in ks}
  rowpos={int(r):j for j,r in enumerate(rows_subset.tolist())}
  with torch.no_grad():
   zall=(x-mean)@B.T
   for ei,idx in enumerate(groups):
    mask=test_mask[idx];ii=idx[mask]
    if len(ii)==0:continue
    rows=rec_rows_d[ii];xx=x[rows];h=H[ii];w=rec_w_d[ii].unsqueeze(1)
    # direct row positions are unique in top8 per row
    tgt_index=torch.tensor([rowpos[int(r)] for r in rows.tolist()],device=dev,dtype=torch.long)
    y=h@D[ei].T
    full.index_add_(0,tgt_index,w*y)
    if score_source=='oracle':score=(h*h)*colnorm[ei].unsqueeze(0)
    elif score_source=='probe':
     zz=zall[rows];hp=torch.nn.functional.silu(zz@Pg[ei].T)*(zz@Pu[ei].T);score=(hp*hp)*colnorm[ei].unsqueeze(0)
    elif score_source=='static':score=static_scores[ei].unsqueeze(0).expand_as(h)
    else:score=torch.rand_like(h)
    for k in ks:
     idxk=torch.argsort(score,descending=True,dim=1)[:,:k];hm=torch.zeros_like(h);hm.scatter_(1,idxk,h.gather(1,idxk));truncs[k].index_add_(0,tgt_index,w*(hm@D[ei].T))
   refn=full.norm(dim=1).clamp_min(1e-20)
   for k in ks:
    err=(truncs[k]-full).norm(dim=1)/refn;out[f'k{k}']={'mixture_rel_mean':float(err.mean().cpu()),'mixture_rel_p90':float(torch.quantile(err,.9).cpu())}
  return out
 results={'oracle':eval_sets('oracle'),'probe':eval_sets('probe'),'static':eval_sets('static'),'random':eval_sets('random')}
 obj={'schema':'qwen4boom.dynamic-channel-probe-pilot.v1','status':'FP32_LAYERWISE_DYNAMIC_SELECTION_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':layer,'rows':n,'experts':len(experts),'rank':args.rank,'device':str(dev),'history':hist,'results':results,'param_accounting':{'shared_projection_params':args.rank*x.shape[1],'probe_params_per_expert':2*512*args.rank,'probe_fraction_of_original_expert_params':(2*512*args.rank)/(3*2048*512)}}
 Path(args.out).write_text(json.dumps(obj,indent=2)+'\n')
 if args.checkpoint:torch.save({'B':B.detach().cpu(),'Pg':[p.detach().cpu() for p in Pg],'Pu':[p.detach().cpu() for p in Pu],'used':chosen},args.checkpoint)
 print('final',json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
