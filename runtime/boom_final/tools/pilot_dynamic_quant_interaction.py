#!/usr/bin/env python3
"""Measure interaction of oracle dynamic channel truncation with quantized experts."""
import sys,json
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
def tensors(path):
 r=GGUFReader(path);return {t.name:t for t in r.tensors}
def deq(t,raw):return bf16_arr(raw) if t.tensor_type.name=='BF16' else dequantize(raw,t.tensor_type)
def load_expert(ts,layer,e):
 if f'blk.{layer}.ffn_gate_up_exps.weight' in ts:
  t=ts[f'blk.{layer}.ffn_gate_up_exps.weight'];gu=torch.tensor(deq(t,np.asarray(t.data[e])),dtype=torch.float32);td=ts[f'blk.{layer}.ffn_down_exps.weight'];d=torch.tensor(deq(td,np.asarray(td.data[e])),dtype=torch.float32)
  return gu[:INTER],gu[INTER:],d
 return tuple(torch.tensor(deq(ts[f'blk.{layer}.ffn_{kind}_exps.weight'],np.asarray(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e])),dtype=torch.float32) for kind in ['gate','up','down'])
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
torch.set_num_threads(10)
layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher_path='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf';quant_path='/home/ubuntu/models/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf';nrows=1024
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:nrows].copy();ids=load_ids(dump,layer)[:nrows]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long);n=len(xt)
print('metadata',flush=True);ts0=tensors(teacher_path);tsq=tensors(quant_path);router=torch.from_numpy(np.asarray(ts0[f'blk.{layer}.ffn_gate_inp.weight'].data)).float();probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
freq=torch.bincount(idt.reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:64] if freq[int(z)]>0]
ks=[64,128,256,384]
full_bf=torch.zeros_like(xt);full_q=torch.zeros_like(xt);tr_q={k:torch.zeros_like(xt) for k in ks};tr_bf={k:torch.zeros_like(xt) for k in ks}
for ii,e in enumerate(used):
 if ii%16==0:print('expert',ii,flush=True)
 pos=[];ww=[]
 for i in range(n):
  z=(idt[i]==e).nonzero().reshape(-1)
  if len(z):pos.append(i);ww.append(float(sel[i,int(z[0])]))
 if not pos:continue
 rows=torch.tensor(pos,dtype=torch.long);w=torch.tensor(ww).unsqueeze(1);xx=xt[rows]
 g0,u0,d0=load_expert(ts0,layer,e);gq,uq,dq=load_expert(tsq,layer,e)
 h0=expert_h(xx,g0,u0);hq=expert_h(xx,gq,uq);y0=h0@d0.T;yq=hq@dq.T;full_bf[rows]+=w*y0;full_q[rows]+=w*yq
 for label,h,d,store in [('bf',h0,d0,tr_bf),('q',hq,dq,tr_q)]:
  col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0)
  for k in ks:
   idx=torch.argsort(score,descending=True,dim=1)[:,:k];hm=torch.zeros_like(h);hm.scatter_(1,idx,h.gather(1,idx));store[k][rows]+=w*(hm@d.T)
def rel(a,b):return ((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)).mean()
res={'schema':'qwen4boom.dynamic-quant-interaction.v1','status':'EXPERT_MIXTURE_ORACLE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':layer,'rows':n,'experts':len(used)}
res['q3_full_vs_bf16_full']=float(rel(full_q,full_bf))
for k in ks:
 res[f'bf16_oracle_k{k}_vs_bf16_full']=float(rel(tr_bf[k],full_bf));res[f'q3_oracle_k{k}_vs_bf16_full']=float(rel(tr_q[k],full_bf));res[f'q3_oracle_k{k}_vs_q3_full_incremental']=float(rel(tr_q[k],full_q))
print(json.dumps(res,indent=2),flush=True)
Path('/home/ubuntu/models/dynamic_quant_interaction_l10.json').write_text(json.dumps(res,indent=2)+'\n')
