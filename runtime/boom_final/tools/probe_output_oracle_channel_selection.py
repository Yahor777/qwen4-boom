#!/usr/bin/env python3
"""Output-aware oracle channel selection probe for dynamic expert execution."""
import sys,json
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
HID=2048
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
torch.set_num_threads(8);layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf'
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:512].copy();ids=load_ids(dump,layer)[:512]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long);r=GGUFReader(teacher);ts={t.name:t for t in r.tensors}
freq=torch.bincount(idt.reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:6] if freq[int(z)]>0]
out={'schema':'qwen4boom.output-oracle-channel-selection.v1','status':'FIXED_COEFFICIENT_GREEDY_ORACLE_DIAGNOSTIC_NOT_PREDICTOR_PROOF','experts':{}}
for e in used:
 g=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_gate_exps.weight'].data[e]),dtype=torch.float32);u=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_up_exps.weight'].data[e]),dtype=torch.float32);d=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_down_exps.weight'].data[e]),dtype=torch.float32)
 rows=(idt==e).any(1).nonzero().reshape(-1)[:40]
 if len(rows)<20:continue
 xx=xt[rows];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);contrib=h.unsqueeze(2)*d.T.unsqueeze(0) # rows x channels x out
 full=contrib.sum(1);col=(d*d).mean(0);score=(h*h)*col
 res={'rows':len(rows)}
 for k in [64,128,192,256]:
  errs=[];errs_energy=[];overlaps=[]
  for j in range(len(rows)):
   target=full[j];v=contrib[j];sel=[];remaining=set(range(512));cur=torch.zeros(HID);resid=target.clone()
   for step in range(k):
    best=None;bestgain=0.0
    # vectorized fixed-coefficient greedy gain for adding each remaining contribution
    idx=torch.tensor(list(remaining),dtype=torch.long);vv=v[idx];gain=2*(vv@resid)-(vv*vv).sum(1)
    bi=int(torch.argmax(gain));bi_idx=int(idx[bi])
    if float(gain[bi])<=0 and step>0:break
    sel.append(bi_idx);remaining.remove(bi_idx);cur=cur+v[bi_idx];resid=target-cur
   idxe=torch.argsort(score[j],descending=True)[:k]
   ye=torch.zeros(HID);ye=(h[j,idxe].unsqueeze(1)*d[:,idxe].T).sum(0)
   ycur=(h[j,sel].unsqueeze(1)*d[:,sel].T).sum(0)
   errs.append(float((ycur-target).norm()/target.norm().clamp_min(1e-20)));errs_energy.append(float((ye-target).norm()/target.norm().clamp_min(1e-20)));overlaps.append(len(set(sel)&set(idxe.tolist()))/k)
  res[f'k{k}']={'greedy_output_rel_error':float(np.mean(errs)),'energy_oracle_rel_error':float(np.mean(errs_energy)),'mean_set_overlap':float(np.mean(overlaps))}
 print(e,res,flush=True);out['experts'][str(e)]=res
Path('/home/ubuntu/models/output_oracle_channel_selection_l10.json').write_text(json.dumps(out,indent=2)+'\n')
