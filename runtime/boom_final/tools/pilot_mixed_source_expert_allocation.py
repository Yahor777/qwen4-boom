#!/usr/bin/env python3
"""Layerwise pilot for mixed-bit expert allocation using already quantized source models.

This measures exact teacher-mixture error on activation_capture_c4 routed rows with unverified self-describing provenance. It is an
allocation diagnostic, not downstream proof and not a runnable packed runtime.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize
HID=2048;INTER=512

def bf16_arr(raw):
 u=np.asarray(raw).view(np.uint16).astype(np.uint32)<<16
 return u.view(np.float32)
def load_ids(dump,layer):
 chunks=sorted(Path(dump).glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]));ids=[]
 for cp in chunks:
  ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','));raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8);arr=np.empty((ne1,ne0),dtype=np.int32)
  for row in range(ne1):
   base=row*nb1
   for j in range(ne0):arr[row,j]=np.frombuffer(raw[base+j*nb0:base+j*nb0+4],dtype=np.int32)[0]
  ids.append(arr)
 return np.concatenate(ids,axis=0)
def load_act(dump,layer,max_rows=0):
 x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID).copy();ids=load_ids(dump,layer);n=min(len(x),len(ids))
 if max_rows:n=min(n,max_rows)
 return torch.tensor(x[:n]),torch.tensor(ids[:n],dtype=torch.long)
def tensors(path):
 r=GGUFReader(path);return {t.name:t for t in r.tensors}
def deq(t,raw):
 if t.tensor_type.name=='BF16':return bf16_arr(raw)
 return dequantize(raw,t.tensor_type)
def load_expert(ts,layer,e):
 if f'blk.{layer}.ffn_gate_up_exps.weight' in ts:
  t=ts[f'blk.{layer}.ffn_gate_up_exps.weight'];gu=torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32)
  td=ts[f'blk.{layer}.ffn_down_exps.weight'];d=torch.tensor(deq(td,np.asarray(td.data[e])),dtype=torch.float32)
  return (gu[:INTER],gu[INTER:],d)
 out=[]
 for kind in ['gate','up','down']:
  t=ts[f'blk.{layer}.ffn_{kind}_exps.weight']
  out.append(torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32))
 return tuple(out)
def expert_bytes(ts,layer):
 a=int(ts[f'blk.{layer}.ffn_gate_up_exps.weight'].n_bytes)//256;b=int(ts[f'blk.{layer}.ffn_down_exps.weight'].n_bytes)//256
 return a+b
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('q3');ap.add_argument('iq2');ap.add_argument('iq1');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--max-rows',type=int,default=512);ap.add_argument('--max-experts',type=int,default=32);ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 x,ids=load_act(args.activation_dump,args.layer,args.max_rows);n=len(x)
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
 print('loading metadata',flush=True);ts0=tensors(args.teacher);sources={'q3':tensors(args.q3),'iq2':tensors(args.iq2),'iq1':tensors(args.iq1)}
 rt=ts0[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 # allocator statistics are train-only; validation/test rows are never used to rank experts
 fit_ids=ids[fit];fit_sel=sel[fit]
 freq=torch.bincount(fit_ids.reshape(-1),minlength=256);mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 order=torch.argsort(mass,descending=True);used=[int(z) for z in order[:args.max_experts] if freq[int(z)]>0]
 print('used',len(used),flush=True)
 teacher={};quant={k:{} for k in sources};weights={}
 for i,e in enumerate(used):
  print('load expert',i,e,flush=True)
  teacher[e]=load_expert(ts0,args.layer,e)
  for k,ts in sources.items():quant[k][e]=load_expert(ts,args.layer,e)
  mask=(ids==e).any(1);pos=mask.nonzero().reshape(-1);w=torch.zeros(n)
  for row in pos.tolist():
   col=int((ids[row]==e).nonzero()[0,0]);w[row]=sel[row,col]
  weights[e]=w
 def mixture(experts,assignment=None):
  out=torch.zeros(n,HID)
  for e in used:
   pos=(ids==e).any(1).nonzero().reshape(-1)
   if not len(pos):continue
   src=experts[assignment[e]][e] if assignment is not None else experts[e]
   g,u,d=src;h=expert_h(x[pos],g,u)
   out.index_add_(0,pos,(h@d.T)*weights[e][pos].unsqueeze(1))
  return out
 def metrics(y,ref):return {'rel_l2_mean':float(((y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)).mean()),'cos_mean':float(torch.nn.functional.cosine_similarity(y,ref,dim=1).mean())}
 ref=mixture(teacher)
 results={};bytes_per={k:expert_bytes(ts,args.layer) for k,ts in sources.items()}
 for k in sources:
  y=mixture(quant[k]);results['uniform_'+k]={'train':metrics(y[fit],ref[fit]),'test':metrics(y[test],ref[test]),'avg_bytes_per_selected_expert':bytes_per[k]}
 def eval_assignment(name,assign):
  y=mixture(quant,assign);avgb=sum(bytes_per[assign[e]] for e in used)/len(used)
  results[name]={'train':metrics(y[fit],ref[fit]),'test':metrics(y[test],ref[test]),'avg_bytes_per_selected_expert':avgb,'counts':{k:sum(assign[e]==k for e in used) for k in sources}}
 for topq3,nextiq2 in [(8,0),(16,0),(2,30),(4,28),(8,24),(12,20),(16,16),(24,8)]:
  assign={e:'iq1' for e in used}
  for e in used[:topq3]:assign[e]='q3'
  for e in used[topq3:topq3+nextiq2]:assign[e]='iq2'
  eval_assignment(f'importance_q3top{topq3}_iq2next{nextiq2}_iq1tail',assign)
 # reverse control: lowest-importance experts receive q3
 assign={e:'iq1' for e in used}
 for e in used[-8:]:assign[e]='q3'
 eval_assignment('reverse_control_q3bottom8_iq1tail',assign)
 out={'schema':'qwen4boom.mixed-source-allocation-pilot.v1','status':'EXPERT_MIXTURE_ALLOCATION_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':args.layer,'rows':n,'selected_experts':len(used),'importance':'router probability mass on train split only; experts outside selected top set omitted consistently','bytes_per_expert':bytes_per,'results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
