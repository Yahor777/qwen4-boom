#!/usr/bin/env python3
"""Train ranking-oriented low-rank probes for dynamic expert channel selection."""
import argparse,json,time
from pathlib import Path
import torch

def parse_args():
 p=argparse.ArgumentParser();p.add_argument('bundle');p.add_argument('--rows',type=int,default=8192);p.add_argument('--experts',type=int,default=64);p.add_argument('--rank',type=int,default=64);p.add_argument('--arch',choices=['linear','swiglu','mlp'],default='linear');p.add_argument('--fit',choices=['ce','ridge'],default='ce');p.add_argument('--epochs',type=int,default=300);p.add_argument('--lr',type=float,default=0.003);p.add_argument('--target-power',type=float,default=1.0);p.add_argument('--seed',type=int,default=991);p.add_argument('--device',default='cuda');p.add_argument('--out',required=True);p.add_argument('--checkpoint',default='')
 return p.parse_args()
def act_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 args=parse_args();torch.manual_seed(args.seed);dev=torch.device(args.device if args.device=='cpu' or torch.cuda.is_available() else 'cpu')
 bundle=torch.load(args.bundle,map_location='cpu',weights_only=False);layer=int(bundle['layer']);x_cpu=bundle['x'][:args.rows].clone();ids_cpu=bundle['ids'][:args.rows].clone();router=bundle['router'].float();n=len(x_cpu)
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(args.seed));train_rows=perm[:int(n*.75)].sort().values;test_rows=perm[int(n*.75):].sort().values
 probs=torch.softmax(x_cpu@router.T,1);sel=torch.gather(probs,1,ids_cpu);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 mass=torch.zeros(256)
 for e in range(256):
  m=ids_cpu[train_rows]==e
  if m.any():mass[e]=sel[train_rows][m].sum()
 chosen=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 experts=[]
 for e in chosen:experts.append((e,bundle['experts'][f'{e}_gate'].float(),bundle['experts'][f'{e}_up'].float(),bundle['experts'][f'{e}_down'].float()))
 del bundle
 rec_rows=[];rec_eidx=[];rec_w=[]
 pos={e:i for i,(e,_,_,_) in enumerate(experts)}
 for i in range(n):
  for j,e in enumerate(ids_cpu[i].tolist()):
   if e in pos:rec_rows.append(i);rec_eidx.append(pos[e]);rec_w.append(float(sel[i,j]))
 rec_rows=torch.tensor(rec_rows,dtype=torch.long);rec_eidx=torch.tensor(rec_eidx,dtype=torch.long);rec_w=torch.tensor(rec_w,dtype=torch.float32)
 x=x_cpu.to(dev);rec_rows_d=rec_rows.to(dev);rec_eidx_d=rec_eidx.to(dev);rec_w_d=rec_w.to(dev);train_mask=torch.isin(rec_rows,train_rows).to(dev);test_mask=torch.isin(rec_rows,test_rows).to(dev)
 G=[];U=[];D=[];col=[]
 for e,g,u,d in experts:G.append(g.to(dev));U.append(u.to(dev));D.append(d.to(dev));col.append((d*d).mean(0).to(dev))
 col=torch.stack(col);M=len(rec_rows);H=torch.empty((M,512),device=dev);groups=[]
 for ei,(e,g,u,d) in enumerate(experts):
  idx=(rec_eidx_d==ei).nonzero().reshape(-1);groups.append(idx);xx=x[rec_rows_d[idx]];H[idx]=act_h(xx,g,u)
 key_to_index={(int(rec_rows[i]),int(rec_eidx[i])):i for i in range(M)}
 score0=(H*H)*col[rec_eidx_d]
 scorepow=score0.pow(args.target_power)
 q=scorepow/scorepow.sum(1,keepdim=True).clamp_min(1e-20)
 target_entropy=float((-(q*torch.log(q.clamp_min(1e-30))).sum(1)).mean().cpu())
 print('prepared',{'rows':n,'assignments':M,'experts':len(experts),'device':str(dev),'arch':args.arch,'target_entropy':target_entropy},flush=True)
 xin=x[train_rows.to(dev)];mean=xin.mean(0,keepdim=True);xc=xin-mean;cov=xc.T@xc/len(xc);evecs=torch.linalg.eigh(cov).eigenvectors.flip(-1)
 B=torch.nn.Parameter(evecs[:,:args.rank].T.clone())
 def mk():return torch.nn.Parameter(torch.randn(len(experts),512,args.rank,device=dev)*0.02)
 if args.arch=='linear':
  C=mk();bias=torch.nn.Parameter(torch.zeros(len(experts),512,device=dev));params=[B,C,bias]
 elif args.arch=='mlp':
  hidden=min(128,args.rank)
  C1=torch.nn.Parameter(torch.randn(len(experts),hidden,args.rank,device=dev)*0.02);C2=torch.nn.Parameter(torch.randn(len(experts),512,hidden,device=dev)*0.02);b1=torch.nn.Parameter(torch.zeros(len(experts),hidden,device=dev));bias=torch.nn.Parameter(torch.zeros(len(experts),512,device=dev));params=[B,C1,C2,b1,bias]
 else:
  Cg=mk();Cu=mk();params=[B,Cg,Cu]
 hist=[]
 if args.fit=='ridge' and args.arch=='linear':
  with torch.no_grad():
   zall_train=(x[rec_rows_d]-mean)@B.T
   for ei,idx in enumerate(groups):
    tr=idx[train_mask[idx]]
    if len(tr)<8:continue
    zz=zall_train[tr];yy=torch.log(score0[tr]+1e-12);yb=yy.mean(0);yc=yy-yb
    a=zz.T@zz;a+=torch.eye(args.rank,device=dev)*a.diag().mean().clamp_min(1e-20)*1e-2
    coef=torch.linalg.solve(a,zz.T@yc)
    C[ei].copy_(coef.T);bias[ei].copy_(yb)
  hist.append({'epoch':0,'train_ce':0.0,'elapsed':0.0});print('ridge_fit_done',flush=True)
 opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-5);t0=time.time()
 def logits_for(rows,ei=None):
  z=(x[rows]-mean)@B.T
  if ei is not None:
   if args.arch=='linear':return z@C[ei].T
   hp=torch.nn.functional.silu(z@Cg[ei].T)*(z@Cu[ei].T);return torch.log(hp*hp+1e-12)+torch.log(col[ei]+1e-20)
 def loss_train():
  z=(x[rec_rows_d]-mean)@B.T;losses=[]
  for ei,idx in enumerate(groups):
   tr=idx[train_mask[idx]]
   if len(tr)<8:continue
   zz=z[tr]
   if args.arch=='linear':lg=torch.einsum('nr,ecr->nec',zz,C[ei].unsqueeze(0)).squeeze(1) if False else zz@C[ei].T+bias[ei]
   elif args.arch=='mlp':
    hm=torch.nn.functional.gelu(zz@C1[ei].T+b1[ei]);lg=hm@C2[ei].T+bias[ei]+torch.log(col[ei]+1e-20)
   else:
    hp=torch.nn.functional.silu(zz@Cg[ei].T)*(zz@Cu[ei].T);lg=torch.log(hp*hp+1e-12)+torch.log(col[ei]+1e-20)
   ce=-(q[tr]*torch.log_softmax(lg,dim=1)).sum(1).mean();losses.append(ce)
  return torch.stack(losses).mean()
 for ep in range(1,(0 if args.fit=='ridge' else args.epochs)+1):
  opt.zero_grad(set_to_none=True);loss=loss_train();loss.backward();opt.step()
  if ep in (1,10,50,100,150,200,250,300,400) or ep==args.epochs:
   hist.append({'epoch':ep,'train_ce':float(loss.detach().cpu()),'elapsed':time.time()-t0});print(hist[-1],flush=True)
 def eval_method(method,ks=(64,128,256,384)):
  out={};rows_subset=test_rows;full=torch.zeros((len(rows_subset),x.shape[1]),device=dev);truncs={k:torch.zeros_like(full) for k in ks};masscov={k:[] for k in ks};recall={k:[] for k in ks};rowpos={int(r):j for j,r in enumerate(rows_subset.tolist())}
  with torch.no_grad():
   zall=(x-mean)@B.T
   for ei,idx in enumerate(groups):
    ii=idx[test_mask[idx]]
    if len(ii)==0:continue
    rows=rec_rows_d[ii];h=H[ii];w=rec_w_d[ii].unsqueeze(1);tgt=torch.tensor([rowpos[int(r)] for r in rows.tolist()],device=dev,dtype=torch.long)
    full.index_add_(0,tgt,w*(h@D[ei].T))
    oracle_score=(h*h)*col[ei].unsqueeze(0)
    if method=='oracle':score=oracle_score
    elif method in ('probe','probe_prev_half','probe_static_half','prev'):
     zz=zall[rows]
     if args.arch=='linear':score=zz@C[ei].T+bias[ei]
     elif args.arch=='mlp':
      hm=torch.nn.functional.gelu(zz@C1[ei].T+b1[ei]);score=hm@C2[ei].T+bias[ei]+torch.log(col[ei]+1e-20)
     else:
      hp=torch.nn.functional.silu(zz@Cg[ei].T)*(zz@Cu[ei].T);score=torch.log(hp*hp+1e-12)+torch.log(col[ei]+1e-20)
    elif method=='static':
     tr=idx[train_mask[idx]];score=(((H[tr]*H[tr])*col[ei].unsqueeze(0)).mean(0)).unsqueeze(0).expand_as(h)
    else:score=torch.rand_like(h)
    static_order=None;prev_orders=None
    if method in ('probe_prev_half','probe_static_half','prev'):
     tr=idx[train_mask[idx]];static_order=torch.argsort(((H[tr]*H[tr])*col[ei].unsqueeze(0)).mean(0),descending=True)
     prev_orders=[];prev_has=[]
     for gi in ii.tolist():
      row=int(rec_rows[gi]);pi=key_to_index.get((row-1,ei),-1)
      if pi>=0:
       ps=(H[pi]*H[pi])*col[ei];prev_orders.append(torch.argsort(ps,descending=True));prev_has.append(True)
      else:
       prev_orders.append(static_order);prev_has.append(False)
    for k in ks:
     truth=torch.argsort(oracle_score,descending=True,dim=1)[:,:k]
     if method in ('probe_prev_half','probe_static_half','prev'):
      kb=k//2 if method!='prev' else k
      base=torch.zeros((len(rows),512),dtype=torch.bool,device=dev)
      for z,po in enumerate(prev_orders):base[z,((static_order if method=='probe_static_half' else po)[:kb])]=True
      if method=='prev':
       pred=base.nonzero()[:,1].reshape(len(rows),k) if len(rows) else torch.empty((0,k),dtype=torch.long,device=dev)
      else:
       masked=score.clone();masked[base]=-1e30;restn=k-kb;rest=torch.argsort(masked,descending=True,dim=1)[:,:restn]
       pred=torch.cat([base.nonzero()[:,1].reshape(len(rows),kb),rest],dim=1)
     else:
      pred=torch.argsort(score,descending=True,dim=1)[:,:k]
     ph=torch.zeros((len(pred),512),dtype=torch.bool,device=dev);th=torch.zeros_like(ph)
     ph.scatter_(1,pred,True);th.scatter_(1,truth,True)
     rec=((ph&th).sum(1).float()/k).cpu().tolist()
     covr=(oracle_score.gather(1,pred).sum(1)/oracle_score.sum(1).clamp_min(1e-20)).cpu().tolist()
     recall[k]+=rec;masscov[k]+=covr
     hm=torch.zeros_like(h);hm.scatter_(1,pred,h.gather(1,pred));truncs[k].index_add_(0,tgt,w*(hm@D[ei].T))
   refn=full.norm(dim=1).clamp_min(1e-20)
   for k in ks:
    err=(truncs[k]-full).norm(dim=1)/refn;out[f'k{k}']={'mixture_rel_mean':float(err.mean().cpu()),'mixture_rel_p90':float(torch.quantile(err,.9).cpu()),'oracle_recall':float(torch.tensor(recall[k]).mean()) if recall[k] else 0,'oracle_mass_coverage':float(torch.tensor(masscov[k]).mean()) if masscov[k] else 0}
  return out
 results={m:eval_method(m) for m in ['oracle','probe','prev','probe_prev_half','probe_static_half','static','random']}
 obj={'schema':'qwen4boom.dynamic-score-probe-pilot.v1','status':'FP32_LAYERWISE_DYNAMIC_SELECTION_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':layer,'rows':n,'experts':len(experts),'rank':args.rank,'arch':args.arch,'fit':args.fit,'target_power':args.target_power,'device':str(dev),'target_entropy':target_entropy,'history':hist,'results':results,'param_accounting':{'shared_projection_params':args.rank*x.shape[1],'probe_params_per_expert':(1 if args.arch=='linear' else 2)*512*args.rank}}
 Path(args.out).write_text(json.dumps(obj,indent=2)+'\n')
 if args.checkpoint:torch.save({'arch':args.arch,'B':B.detach().cpu(),'params':[p.detach().cpu() for p in params[1:]],'used':chosen},args.checkpoint)
 print('final',json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
