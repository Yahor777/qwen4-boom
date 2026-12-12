#!/usr/bin/env python3
"""Pilot dynamic per-token expert channel selection with exact selected-channel evaluation."""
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
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
torch.set_num_threads(8)
layer=10;dump='/home/ubuntu/models/activation_capture_c4';teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf';rowsmax=1024
x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:rowsmax].copy();ids=load_ids(dump,layer)[:rowsmax]
xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long);n=len(xt);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
r=GGUFReader(teacher);ts={t.name:t for t in r.tensors};router=torch.from_numpy(np.asarray(ts[f'blk.{layer}.ffn_gate_inp.weight'].data)).float();probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
freq=torch.bincount(idt[fit].reshape(-1),minlength=256);used=[int(z) for z in torch.argsort(freq,descending=True)[:12] if freq[int(z)]>0]
# shared input covariance basis from fit activations, weighted equally per token
cov=xt[fit].T@xt[fit];eig=torch.linalg.eigh(cov).eigenvectors.flip(-1)
out={'schema':'qwen4boom.dynamic-expert-channel-pilot.v1','status':'BF16_LOCAL_DYNAMIC_SELECTION_DIAGNOSTIC_NOT_RUNTIME_PROOF','layer':layer,'rows':n,'experts':{}}
for e in used:
 g0=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_gate_exps.weight'].data[e]),dtype=torch.float32);u0=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_up_exps.weight'].data[e]),dtype=torch.float32);d=torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_down_exps.weight'].data[e]),dtype=torch.float32)
 rows=(idt==e).any(1).nonzero().reshape(-1)
 if len(rows)<32:continue
 rowsw=torch.zeros(n)
 for row in rows.tolist():rowsw[row]=sel[row,int((idt[row]==e).nonzero()[0,0])]
 xx=xt[rows];h=expert_h(xx,g0,u0);col=(d*d).mean(0);score=(h*h)*col.unsqueeze(0);full=h@d.T
 res={'rows':len(rows)}
 for k in [64,128,192]:
  methods={}
  # oracle dynamic top-k exact channel evaluation
  idxoracle=torch.argsort(score,descending=True,dim=1)[:,:k]
  # static aggregate train-only channels
  trainmask=torch.isin(rows,fit)
  agg=torch.argsort((score[trainmask]).mean(0),descending=True)[:k]
  idxstatic=agg.unsqueeze(0).expand(len(rows),k)
  methods['oracle_dynamic']=idxoracle;methods['static_aggregate']=idxstatic
  # low-rank input-probe predicted hidden activity, then exact evaluation of predicted channels
  for rank in [32,64,128]:
   B=eig[:,:rank].T
   # activation-aware least-squares probes to full gate/up preactivations on fit rows for this expert
   z=xx[trainmask]@B.T
   tg=xx[trainmask]@g0.T;tu=xx[trainmask]@u0.T
   cg=torch.linalg.lstsq(z,tg).solution;cu=torch.linalg.lstsq(z,tu).solution
   pg=(xx@B.T)@cg;pu=(xx@B.T)@cu;hp=torch.nn.functional.silu(pg)*pu;ps=(hp*hp)*col.unsqueeze(0)
   methods[f'probe_input_pca_r{rank}']=torch.argsort(ps,descending=True,dim=1)[:,:k]
  # random same-k control
  gen=torch.Generator().manual_seed(1234);methods['random']=torch.stack([torch.randperm(INTER,generator=gen)[:k] for _ in range(len(rows))])
  for name,idx in methods.items():
   oracle=torch.argsort(score,descending=True,dim=1)[:,:k]
   inter=torch.tensor([len(set(a.tolist())&set(b.tolist()))/k for a,b in zip(idx,oracle)])
   # exact selected channel output: true h, but omitted channels zeroed
   y=torch.zeros_like(full)
   for j in range(len(rows)):
    ii=idx[j];hh=torch.zeros(INTER);hh[ii]=h[j,ii];y[j]=hh@d.T
   err=(y-full).norm(dim=1)/full.norm(dim=1).clamp_min(1e-20)
   testmask=~trainmask
   res[f'{name}_k{k}']={'oracle_recall':float(inter.mean()),'rel_output_error_all':float(err.mean()),'rel_output_error_test':float(err[testmask].mean()) if testmask.any() else float(err.mean())}
 print(e,res,flush=True);out['experts'][str(e)]=res
Path('/home/ubuntu/models/dynamic_expert_channels_l10.json').write_text(json.dumps(out,indent=2)+'\n')
