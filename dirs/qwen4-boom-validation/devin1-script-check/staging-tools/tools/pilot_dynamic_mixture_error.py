#!/usr/bin/env python3
"""Measure exact dynamic per-token channel truncation at mixture level."""
import sys,json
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
torch.set_num_threads(12)
layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf';nrows=1024
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:nrows].copy();ids=load_ids(dump,layer)[:nrows]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long);r=GGUFReader(teacher);ts={t.name:t for t in r.tensors};router=torch.from_numpy(np.asarray(ts[f'blk.{layer}.ffn_gate_inp.weight'].data)).float();probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
freq=torch.bincount(idt.reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:64] if freq[int(z)]>0]
full=torch.zeros_like(xt);trunc={k:torch.zeros_like(xt) for k in [64,128,192,256,384]};bytes_est={k:0 for k in trunc}
for e in used:
 g=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_gate_exps.weight'].data[e]),dtype=torch.float32);u=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_up_exps.weight'].data[e]),dtype=torch.float32);d=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_down_exps.weight'].data[e]),dtype=torch.float32)
 pos=[];ww=[]
 for i in range(nrows):
  z=(idt[i]==e).nonzero().reshape(-1)
  if len(z):pos.append(i);ww.append(float(sel[i,int(z[0])]))
 if not pos:continue
 rows=torch.tensor(pos,dtype=torch.long);w=torch.tensor(ww).unsqueeze(1);xx=xt[rows];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0);y=h@d.T;full[rows]+=w*y
 for k in trunc:
  idx=torch.argsort(score,descending=True,dim=1)[:,:k];hm=torch.zeros_like(h);hm.scatter_(1,idx,h.gather(1,idx));trunc[k][rows]+=w*(hm@d.T);bytes_est[k]+=k*3*2048*2 # BF16 parameter count proxy bytes at fp16; comparative only
ref=full.clone();res={'layer':layer,'rows':nrows,'experts':len(used),'status':'EXACT_DYNAMIC_CHANNEL_UPPER_BOUND_MIXTURE_DIAGNOSTIC_NOT_RUNTIME_PROOF'}
refn=ref.norm(dim=1).clamp_min(1e-20)
for k,y in trunc.items():
 err=(y-ref).norm(dim=1)/refn;res[f'k{k}']={'mixture_rel_mean':float(err.mean()),'mixture_rel_p90':float(torch.quantile(err,.9)),'active_param_fraction_vs_full_gateupdown':k/512}
print(json.dumps(res,indent=2))
Path('/home/ubuntu/models/dynamic_mixture_error_l10.json').write_text(json.dumps(res,indent=2)+'\n')
