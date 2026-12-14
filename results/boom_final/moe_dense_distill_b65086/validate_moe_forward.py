#!/usr/bin/env python3
import sys,time,mmap,json
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools');sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from make_hybrid_ple_gguf import parse
from gguf.quants import dequantize,GGMLQuantizationType
from export_capture_npz import iter_qcap
layer=10;model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf';base='/home/ubuntu/repos/qwen4-boom/results/boom_final/moe_dense_distill_b65086'
*_,ts,ds=parse(model);mp={t['name']:t for t in ts};f=open(model,'rb');mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
def tensor(name):
 t=mp[name];raw=np.frombuffer(mm[ds+t['offset']:ds+t['offset']+t['bytes']],dtype=np.uint8)
 a=dequantize(raw,GGMLQuantizationType(t['type']));return a.reshape(tuple(reversed(t['dims'])))
print('loading experts',flush=True)
gu=tensor(f'blk.{layer}.ffn_gate_up_exps.weight');dn=tensor(f'blk.{layer}.ffn_down_exps.weight')
print('loaded',gu.shape,dn.shape,flush=True)
def load_cap(dir,name):
 recs=list(iter_qcap(f'{dir}/{name}-{layer}.qcap'))[1:]
 out=[]
 for r in recs:
  a=r['array'].reshape(r['shape_outer_first'])
  if a.shape[1]==512 and a.shape[2]==8 and a.shape[3]==1:a=a[0,:,:,0]
  else:a=a[0,0]
  out.append(a)
 return np.concatenate(out,axis=0)
x=load_cap(base+'/capture_l10_ctx8192','ffn_moe_in').astype(np.float32)
y=load_cap(base+'/capture_l10_ctx8192','ffn_moe_out').astype(np.float32)
ids=load_cap(base+'/capture_router_l10_ctx8192','ffn_moe_topk').astype(np.int32)
w=load_cap(base+'/capture_router_l10_ctx8192','ffn_moe_weights').astype(np.float32)
print('captures',x.shape,y.shape,ids.shape,w.shape,flush=True)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
xt=torch.tensor(x[:512],device=dev);ids_t=torch.tensor(ids[:512],device=dev);wt=torch.tensor(w[:512],device=dev)
# normalize captured pre-normalization routing weights exactly as runtime does
wt=wt/wt.sum(dim=1,keepdim=True)
gu_t=torch.tensor(gu,device=dev,dtype=torch.float32);dn_t=torch.tensor(dn,device=dev,dtype=torch.float32)
out=torch.zeros_like(xt)
with torch.no_grad():
 for e in range(256):
  mask=ids_t==e
  if not mask.any():continue
  tok,slot=mask.nonzero(as_tuple=True)
  xb=xt[tok]
  gate,up=gu_t[e,:512],gu_t[e,512:]
  h=torch.nn.functional.silu(xb@gate.T)*(xb@up.T)
  ye=h@dn_t[e].T
  out.index_add_(0,tok,ye*wt[tok,slot,None])
yt=torch.tensor(y[:512],device=dev)
res={'shape_gate_up':list(gu.shape),'shape_down':list(dn.shape),'rel_l2':float(torch.linalg.vector_norm(out-yt)/torch.linalg.vector_norm(yt)),'cosine':float(torch.sum(out*yt)/(torch.linalg.vector_norm(out)*torch.linalg.vector_norm(yt))),'pred_norm':float(torch.linalg.vector_norm(out)),'target_norm':float(torch.linalg.vector_norm(yt)),'max_abs_err':float(torch.max(torch.abs(out-yt))),'boundary':'first 512 tokens layer10, captured pre-norm weights renormalized locally; validates tensor orientation and fused gate/up split only, not quality'}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(base+'/MOE_FORWARD_ORIENTATION_VALIDATION.json','w'),indent=2)
