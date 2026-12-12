#!/usr/bin/env python3
"""Joint mixture refit diagnostic for mixed-source quantized expert allocation."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize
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
def deq(t,raw):return bf16_arr(raw) if t.tensor_type.name=='BF16' else dequantize(raw,t.tensor_type)
def load_expert(ts,layer,e):
 if f'blk.{layer}.ffn_gate_up_exps.weight' in ts:
  t=ts[f'blk.{layer}.ffn_gate_up_exps.weight'];gu=torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32);td=ts[f'blk.{layer}.ffn_down_exps.weight'];d=torch.tensor(deq(td,np.asarray(td.data[e])),dtype=torch.float32)
  return gu[:INTER],gu[INTER:],d
 out=[]
 for kind in ['gate','up','down']:
  t=ts[f'blk.{layer}.ffn_{kind}_exps.weight'];out.append(torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32))
 return tuple(out)
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('q3');ap.add_argument('iq2');ap.add_argument('iq1');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=512);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--top-q3',type=int,default=12);ap.add_argument('--next-iq2',type=int,default=20);ap.add_argument('--lam-grid',default='3,10,30,100');ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 x,ids=load_act(args.activation_dump,args.layer,args.rows);n=len(x);nfit=int(n*.75)
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:nfit];test=perm[nfit:]
 print('loading metadata',flush=True);ts0=tensors(args.teacher);sources={'q3':tensors(args.q3),'iq2':tensors(args.iq2),'iq1':tensors(args.iq1)}
 rt=ts0[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 order=torch.argsort(mass,descending=True);used=[int(z) for z in order[:args.experts] if mass[int(z)]>0]
 assign={e:'iq1' for e in used}
 for e in used[:args.top_q3]:assign[e]='q3'
 for e in used[args.top_q3:args.top_q3+args.next_iq2]:assign[e]='iq2'
 print('loading experts',len(used),flush=True)
 teacher={};quant={};weights={}
 for i,e in enumerate(used):
  if i%16==0:print('load',i,flush=True)
  teacher[e]=load_expert(ts0,args.layer,e);quant[e]=load_expert(sources[assign[e]],args.layer,e)
  w=torch.zeros(n);pos=(ids==e).any(1).nonzero().reshape(-1)
  for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
  weights[e]=w
 def mixture(experts,downs=None):
  out=torch.zeros(n,HID)
  for e in used:
   pos=(ids==e).any(1).nonzero().reshape(-1)
   if not len(pos):continue
   g,u,d=experts[e];dd=downs[e] if downs is not None and e in downs else d
   out.index_add_(0,pos,(expert_h(x[pos],g,u)@dd.T)*weights[e][pos].unsqueeze(1))
  return out
 def rel(a,b):return (a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
 print('building reference',flush=True);ref=mixture(teacher);base=mixture(quant)
 results={'assignment_counts':{k:sum(assign[e]==k for e in used) for k in sources},'baseline':{'train':float(rel(base[fit],ref[fit]).mean()),'test':float(rel(base[test],ref[test]).mean())},'lambda_results':{}}
 # joint coordinate-descent down refit on train rows only
 xfit=x[fit];reffit=ref[fit];qslots={}
 for e in used:
  pos=(ids[fit]==e).any(1).nonzero().reshape(-1)
  if len(pos):qslots[e]={'pos':pos}
 hcache={e:expert_h(xfit[sl['pos']],quant[e][0],quant[e][1])*weights[e][fit[sl['pos']]].unsqueeze(1) for e,sl in qslots.items()}
 d0={e:quant[e][2].clone() for e in qslots}
 for lam in [float(z) for z in args.lam_grid.split(',') if z]:
  dcur={e:d0[e].clone() for e in qslots};M=torch.zeros(len(xfit),HID);contrib={}
  for e,sl in qslots.items():
   c=hcache[e]@dcur[e].T;contrib[e]=c;M.index_add_(0,sl['pos'],c)
  hist=[float(rel(M,reffit).mean())]
  for sweep in range(2):
   for e,sl in qslots.items():
    h=hcache[e];base_target=reffit[sl['pos']]-(M[sl['pos']]-contrib[e]);gram=h.T@h;scale=torch.diag(gram).mean().clamp_min(1e-12);reg=lam*scale+1e-10
    dn=torch.linalg.solve(gram+reg*torch.eye(INTER),h.T@base_target+reg*d0[e].T).T
    cn=h@dn.T;M.index_add_(0,sl['pos'],cn-contrib[e]);contrib[e]=cn;dcur[e]=dn
   hist.append(float(rel(M,reffit).mean()))
  dall={e:quant[e][2] for e in quant};dall.update(dcur);qa=mixture(quant,dall)
  results['lambda_results'][str(lam)]={'fit':float(rel(qa[fit],ref[fit]).mean()),'test':float(rel(qa[test],ref[test]).mean()),'fit_history':hist}
  print('lam',lam,results['lambda_results'][str(lam)],flush=True)
 out={'schema':'qwen4boom.mixed-expert-joint-refit-pilot.v1','status':'LAYERWISE_FP32_DOWN_REFIT_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':args.layer,'rows':n,'experts':len(used),'selection':'train split router mass only','results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
