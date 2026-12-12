#!/usr/bin/env python3
"""Evaluate cheap train-only corrections for exact dynamic channel truncation."""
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
torch.set_num_threads(12)
layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf';nrows=1024
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:nrows].copy();ids=load_ids(dump,layer)[:nrows]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long);n=len(xt);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));train=set(perm[:int(n*.75)].tolist());testmask=torch.tensor([i not in train for i in range(n)])
r=GGUFReader(teacher);ts={t.name:t for t in r.tensors};router=torch.from_numpy(np.asarray(ts[f'blk.{layer}.ffn_gate_inp.weight'].data)).float();probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
freq=torch.bincount(idt.reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:64] if freq[int(z)]>0]
ks=[64,128,256,384]
full=torch.zeros_like(xt);tr={k:torch.zeros_like(xt) for k in ks}
# collect per-expert rows for correction fitting
edata={e:{'rows':[],'w':[],'h':[],'y':[],'idx':{k:[] for k in ks}} for e in used}
for e in used:
 g=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_gate_exps.weight'].data[e]),dtype=torch.float32);u=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_up_exps.weight'].data[e]),dtype=torch.float32);d=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_down_exps.weight'].data[e]),dtype=torch.float32)
 pos=[];ww=[]
 for i in range(n):
  z=(idt[i]==e).nonzero().reshape(-1)
  if len(z):pos.append(i);ww.append(float(sel[i,int(z[0])]))
 if not pos:continue
 rows=torch.tensor(pos,dtype=torch.long);w=torch.tensor(ww).unsqueeze(1);xx=xt[rows];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0);y=h@d.T;full[rows]+=w*y
 edata[e].update({'rows':rows,'w':w,'h':h,'y':y,'d':d})
 for k in ks:
  idx=torch.argsort(score,descending=True,dim=1)[:,:k];edata[e]['idx'][k]=idx;hm=torch.zeros_like(h);hm.scatter_(1,idx,h.gather(1,idx));tr[k][rows]+=w*(hm@d.T)
res={'layer':layer,'rows':n,'status':'TRAIN_ONLY_CHEAP_RECOVERY_DIAGNOSTIC_NOT_RUNTIME_PROOF','methods':{}}
methods={}
for k in ks:
 methods[f'oracle_k{k}_raw']=tr[k].clone()
 # uniform scalar per expert plus mean residual correction, fitted only on train rows
 scaled=tr[k].clone();meaned=tr[k].clone();both=tr[k].clone()
 for e in used:
  dat=edata[e]
  if not len(dat.get('rows',[])):continue
  rows=dat['rows'];trainlocal=torch.tensor([int(r) in train for r in rows.tolist()],dtype=torch.bool)
  if not trainlocal.any():continue
  h=dat['h'][trainlocal];y=dat['y'][trainlocal];d=dat['d'];idx=dat['idx'][k][trainlocal];hm=torch.zeros_like(h);hm.scatter_(1,idx,h.gather(1,idx));yt=hm@d.T
  a=(yt*y).sum()/((yt*yt).sum().clamp_min(1e-20));bias=(y-yt).mean(0);bias2=(y-a*yt).mean(0)
  # apply to all rows for this expert
  idxa=dat['idx'][k];hh=dat['h'];hma=torch.zeros_like(hh);hma.scatter_(1,idxa,hh.gather(1,idxa));ya=hma@d.T
  # subtract raw then add corrected for rows
  scaled[rows]-=dat['w']*ya;scaled[rows]+=dat['w']*(a*ya)
  meaned[rows]+=dat['w']*bias
  both[rows]-=dat['w']*ya;both[rows]+=dat['w']*(a*ya+bias2)
 methods[f'oracle_k{k}_uniform_gain']=scaled;methods[f'oracle_k{k}_mean_residual']=meaned;methods[f'oracle_k{k}_gain_mean']=both
refn=full.norm(dim=1).clamp_min(1e-20)
for name,y in methods.items():
 err=(y-full).norm(dim=1)/refn;te=err[testmask]
 res['methods'][name]={'test_rel_mean':float(te.mean()),'test_rel_p90':float(torch.quantile(te,.9)),'all_rel_mean':float(err.mean())}
print(json.dumps(res,indent=2))
Path('/home/ubuntu/models/dynamic_truncation_recovery_l10.json').write_text(json.dumps(res,indent=2)+'\n')
