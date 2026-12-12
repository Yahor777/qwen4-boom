#!/usr/bin/env python3
"""Joint mixture recovery pilot for activation-weighted adaptive-width experts."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
HID=2048;INTER=512
def bf16_arr(raw):
 u=np.asarray(raw).view(np.uint16).astype(np.uint32)<<16;return u.view(np.float32)
def load_ids(dump,layer):
 chunks=sorted(Path(dump).glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]));ids=[]
 for cp in chunks:
  ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','));raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8);arr=np.empty((ne1,ne0),dtype=np.int32)
  for row in range(ne1):
   base=row*nb1
   for j in range(ne0):arr[row,j]=np.frombuffer(raw[base+j*nb0:base+j*nb0+4],dtype=np.int32)[0]
  ids.append(arr)
 return np.concatenate(ids,axis=0)
def load_act(dump,layer,max_rows):
 x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID).copy();ids=load_ids(dump,layer);n=min(len(x),len(ids),max_rows)
 return torch.tensor(x[:n]),torch.tensor(ids[:n],dtype=torch.long)
def tensors(path):
 r=GGUFReader(path);return {t.name:t for t in r.tensors}
def load_expert(ts,layer,e):
 return tuple(torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e]),dtype=torch.float32) for kind in ['gate','up','down'])
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=512);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--mean-width',type=int,default=384);ap.add_argument('--lam-grid',default='3,10,30,100');ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 x,ids=load_act(args.activation_dump,args.layer,args.rows);n=len(x);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
 ts=tensors(args.teacher);rt=ts[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 wide=min(512,int(args.mean_width*1.25));narrow=max(64,int(args.mean_width*.75));cutoff=max(1,len(used)//2)
 width={e:(wide if e in used[:cutoff] else narrow) for e in used}
 teacher={};weights={};positions={};fitpositions={};imp={};pruned={};print('loading experts',len(used),flush=True)
 for e in used:
  teacher[e]=load_expert(ts,args.layer,e)
  pos=(ids==e).any(1).nonzero().reshape(-1);positions[e]=pos
  fp=(ids[fit]==e).any(1).nonzero().reshape(-1);fitpositions[e]=fp
  w=torch.zeros(n)
  for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
  weights[e]=w
  if len(fp):
   rows=fit[fp];g,u,d=teacher[e];h=expert_h(x[rows],g,u);ww=weights[e][rows].unsqueeze(1);imp[e]=(((h*h)*ww).mean(0)*(d*d).mean(0)).cpu()
  else:imp[e]=torch.zeros(INTER)
  idx=torch.argsort(imp[e],descending=True)[:width[e]].sort().values
  g,u,d=teacher[e];pruned[e]=(g[idx],u[idx],d[:,idx],idx)
 def mixture(src,prune=True,downs=None):
  out=torch.zeros(n,HID)
  for e in used:
   pos=positions[e]
   if not len(pos):continue
   if prune:
    g,u,d,idx=src[e];dd=downs[e] if downs is not None and e in downs else d
   else:
    g,u,d=src[e];dd=d
   out.index_add_(0,pos,(expert_h(x[pos],g,u)@dd.T)*weights[e][pos].unsqueeze(1))
  return out
 def rel(a,b):return (a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
 print('reference',flush=True);ref=mixture(teacher,False);base=mixture(pruned,True)
 results={'width_policy':{'mean_width':sum(width.values())/len(width),'wide':wide,'narrow':narrow},'baseline_pruned':{'train':float(rel(base[fit],ref[fit]).mean()),'test':float(rel(base[test],ref[test]).mean())},'independent_refit':{},'joint_refit':{}}
 print('baseline',results['baseline_pruned'],flush=True)
 xfit=x[fit];reffit=ref[fit]
 qslots={e:{'pos':fp} for e,fp in fitpositions.items() if len(fp)}
 hcache={}
 for e,sl in qslots.items():
  rows=fit[sl['pos']];g,u,d,idx=pruned[e];hcache[e]=expert_h(x[rows],g,u)*weights[e][rows].unsqueeze(1)
 # independent expert-local ridge refit comparison
 for lam in [float(z) for z in args.lam_grid.split(',') if z]:
  din={}
  for e,sl in qslots.items():
   rows=fit[sl['pos']];gt,ut,dt=teacher[e];hfull=expert_h(x[rows],gt,ut)*weights[e][rows].unsqueeze(1);target=hfull@dt.T
   h=hcache[e];g0,u0,d0,idx=pruned[e];gram=h.T@h;scale=torch.diag(gram).mean().clamp_min(1e-12);reg=lam*scale+1e-10
   din[e]=torch.linalg.solve(gram+reg*torch.eye(width[e]),h.T@target+reg*d0.T).T
  dall={e:pruned[e][2] for e in pruned};dall.update(din);y=mixture(pruned,True,dall)
  results['independent_refit'][str(lam)]={'fit':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean())}
  print('ind',lam,results['independent_refit'][str(lam)],flush=True)
 # joint coordinate-descent mixture refit
 for lam in [float(z) for z in args.lam_grid.split(',') if z]:
  dcur={e:pruned[e][2].clone() for e in qslots};d0={e:pruned[e][2].clone() for e in qslots};M=torch.zeros(len(xfit),HID);contrib={}
  for e,sl in qslots.items():
   c=hcache[e]@dcur[e].T;contrib[e]=c;M.index_add_(0,sl['pos'],c)
  hist=[float(rel(M,reffit).mean())]
  for sweep in range(2):
   for e,sl in qslots.items():
    h=hcache[e];base_target=reffit[sl['pos']]-(M[sl['pos']]-contrib[e]);gram=h.T@h;scale=torch.diag(gram).mean().clamp_min(1e-12);reg=lam*scale+1e-10
    dn=torch.linalg.solve(gram+reg*torch.eye(width[e]),h.T@base_target+reg*d0[e].T).T
    cn=h@dn.T;M.index_add_(0,sl['pos'],cn-contrib[e]);contrib[e]=cn;dcur[e]=dn
   hist.append(float(rel(M,reffit).mean()))
  dall={e:pruned[e][2] for e in pruned};dall.update(dcur);y=mixture(pruned,True,dall)
  results['joint_refit'][str(lam)]={'fit':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean()),'fit_history':hist}
  print('joint',lam,results['joint_refit'][str(lam)],flush=True)
 out={'schema':'qwen4boom.adaptive-width-joint-refit-pilot.v1','status':'LAYERWISE_FP32_DOWN_REFIT_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':args.layer,'rows':n,'experts':len(used),'selection':'train split router mass and train activation importance only','results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
