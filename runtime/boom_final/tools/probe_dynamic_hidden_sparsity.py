#!/usr/bin/env python3
"""Probe per-token dynamic sparsity/stability of expert hidden channels."""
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
torch.set_num_threads(8)
layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf'
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:1024].copy();ids=load_ids(dump,layer)[:1024]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long)
r=GGUFReader(teacher);ts={t.name:t for t in r.tensors};router=torch.from_numpy(np.asarray(ts[f'blk.{layer}.ffn_gate_inp.weight'].data)).float();probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
freq=torch.bincount(idt.reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:12] if freq[int(z)]>0]
out={'layer':layer,'rows':len(xt),'experts':{}}
for e in used:
 g=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_gate_exps.weight'].data[e]),dtype=torch.float32);u=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_up_exps.weight'].data[e]),dtype=torch.float32);d=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_down_exps.weight'].data[e]),dtype=torch.float32)
 rows=(idt==e).any(1).nonzero().reshape(-1)[:256]
 if len(rows)<16:continue
 h=torch.nn.functional.silu(xt[rows]@g.T)*(xt[rows]@u.T);col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0)
 frac=[];sets=[];union_cover={}
 for row in score:
  srt=torch.sort(row,descending=True).values;cdf=srt.cumsum(0)/srt.sum().clamp_min(1e-20);frac.append([int((cdf<q).sum()+1) for q in [.5,.8,.9,.95,.99]])
  sets.append(set(torch.argsort(row,descending=True)[:128].tolist()))
 mean_frac=np.mean(frac,0)
 # fixed oracle aggregate top128 coverage, and pairwise dynamic-set overlap
 agg=torch.argsort(score.mean(0),descending=True)[:128]
 cover=(score[:,agg].sum(1)/score.sum(1).clamp_min(1e-20)).mean()
 overlaps=[]
 for i in range(min(80,len(sets))):
  for j in range(i+1,min(80,len(sets))):overlaps.append(len(sets[i]&sets[j])/128)
 # correlation of selected channel subsets across first/second half
 out['experts'][str(e)]={'rows':len(rows),'channels_needed_mean':{'p50':float(mean_frac[0]),'p80':float(mean_frac[1]),'p90':float(mean_frac[2]),'p95':float(mean_frac[3]),'p99':float(mean_frac[4])},'fixed_aggregate_top128_dynamic_score_coverage':float(cover),'mean_pairwise_top128_jaccard':float(np.mean(overlaps)) if overlaps else 0.0}
 print(e,out['experts'][str(e)],flush=True)
out['note']='score is per-token h^2 weighted by down-column energy; diagnostic only, not a predictor or downstream proof'
Path('/home/ubuntu/models/dynamic_hidden_sparsity_l10.json').write_text(json.dumps(out,indent=2)+'\n')
