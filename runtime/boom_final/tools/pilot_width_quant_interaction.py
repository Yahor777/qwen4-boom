#!/usr/bin/env python3
"""Measure interaction of adaptive width pruning with existing quantized experts."""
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
 return tuple(torch.tensor(deq(ts[f'blk.{layer}.ffn_{kind}_exps.weight'],np.asarray(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e])),dtype=torch.float32) for kind in ['gate','up','down'])
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('q3');ap.add_argument('iq2');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=2048);ap.add_argument('--experts',type=int,default=96);ap.add_argument('--mean-width',type=int,default=384);ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 x,ids=load_act(args.activation_dump,args.layer,args.rows);n=len(x);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
 print('metadata',flush=True);ts0=tensors(args.teacher);sources={'q3':tensors(args.q3),'iq2':tensors(args.iq2)}
 rt=ts0[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 wide=min(512,int(args.mean_width*1.25));narrow=max(64,int(args.mean_width*.75));cutoff=max(1,len(used)//2);width={e:(wide if e in used[:cutoff] else narrow) for e in used}
 teacher={};quant={k:{} for k in sources};weights={};positions={};fitpositions={};imp={}
 print('loading',len(used),flush=True)
 for ii,e in enumerate(used):
  if ii%24==0:print('load',ii,flush=True)
  teacher[e]=load_expert(ts0,args.layer,e)
  for k,ts in sources.items():quant[k][e]=load_expert(ts,args.layer,e)
  pos=(ids==e).any(1).nonzero().reshape(-1);positions[e]=pos;fp=(ids[fit]==e).any(1).nonzero().reshape(-1);fitpositions[e]=fp
  w=torch.zeros(n)
  for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
  weights[e]=w
  if len(fp):
   rows=fit[fp];g,u,d=teacher[e];h=expert_h(x[rows],g,u);ww=weights[e][rows].unsqueeze(1);imp[e]=(((h*h)*ww).mean(0)*(d*d).mean(0)).cpu()
  else:imp[e]=torch.zeros(INTER)
 def mixture(src,prune):
  out=torch.zeros(n,HID)
  for e in used:
   pos=positions[e]
   if not len(pos):continue
   g,u,d=src[e]
   if prune:
    idx=torch.argsort(imp[e],descending=True)[:width[e]].sort().values;g=g[idx];u=u[idx];d=d[:,idx]
   out.index_add_(0,pos,(expert_h(x[pos],g,u)@d.T)*weights[e][pos].unsqueeze(1))
  return out
 def rel(a,b):return (a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
 print('reference',flush=True);ref=mixture(teacher,False)
 results={'width_policy':{'mean_width':sum(width.values())/len(width),'wide':wide,'narrow':narrow}}
 for label,src in [('bf16',teacher),('q3',quant['q3']),('iq2',quant['iq2'])]:
  for prune in [False,True]:
   y=mixture(src,prune);results[f'{label}_{"pruned" if prune else "full"}']={'train':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean())}
   print(label,prune,results[f'{label}_{"pruned" if prune else "full"}'],flush=True)
 out={'schema':'qwen4boom.width-quant-interaction-pilot.v1','status':'EXPERT_MIXTURE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':args.layer,'rows':n,'experts':len(used),'note':'quantized full matrices are pruned after dequantization; this approximates but does not exactly equal quantize-after-prune','results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
