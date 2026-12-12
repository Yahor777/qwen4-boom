#!/usr/bin/env python3
"""Per-layer expert-mixture sensitivity to existing uniform quantizations."""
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
def deq(t,raw):
 return bf16_arr(raw) if t.tensor_type.name=='BF16' else dequantize(raw,t.tensor_type)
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
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('q3');ap.add_argument('iq2');ap.add_argument('iq1');ap.add_argument('activation_dump');ap.add_argument('--layers',default='0-39');ap.add_argument('--rows',type=int,default=512);ap.add_argument('--experts',type=int,default=12);ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 if '-' in args.layers:a,b=map(int,args.layers.split('-'));layers=list(range(a,b+1))
 else:layers=[int(z) for z in args.layers.split(',')]
 print('loading metadata',flush=True);ts0=tensors(args.teacher);sources={'q3':tensors(args.q3),'iq2':tensors(args.iq2),'iq1':tensors(args.iq1)}
 allout={}
 for layer in layers:
  x,ids=load_act(args.activation_dump,layer,args.rows);n=len(x);fit=list(range(int(n*.75)));test=list(range(int(n*.75),n))
  rt=ts0[f'blk.{layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
  fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
  for e in range(256):
   m=fit_ids==e
   if m.any():mass[e]=fit_sel[m].sum()
  used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
  weights={}
  for e in used:
   w=torch.zeros(n);pos=(ids==e).any(1).nonzero().reshape(-1)
   for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
   weights[e]=w
  def mix(src):
   out=torch.zeros(n,HID)
   for e in used:
    pos=(ids==e).any(1).nonzero().reshape(-1)
    if not len(pos):continue
    g,u,d=src[e];out.index_add_(0,pos,(expert_h(x[pos],g,u)@d.T)*weights[e][pos].unsqueeze(1))
   return out
  teacher={e:load_expert(ts0,layer,e) for e in used};ref=mix(teacher);del teacher
  row={'experts':used,'train_mass_coverage':float(mass[used].sum()/mass.sum().clamp_min(1e-20)),'variants':{}}
  for k,ts in sources.items():
   q={e:load_expert(ts,layer,e) for e in used};y=mix(q);del q
   rel=(y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)
   row['variants'][k]={'train_rel_l2':float(rel[fit].mean()),'test_rel_l2':float(rel[test].mean()),'test_cos':float(torch.nn.functional.cosine_similarity(y[test],ref[test],dim=1).mean())}
  allout[str(layer)]=row
  print(layer,{k:round(v['test_rel_l2'],3) for k,v in row['variants'].items()},flush=True)
 out={'schema':'qwen4boom.layer-quant-sensitivity.v1','status':'PER_LAYER_EXPERT_MIXTURE_DIAGNOSTIC_NOT_DOWNSTREAM_ALLOCATION','rows':args.rows,'top_experts':args.experts,'selection':'train split router mass only','layers':allout}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
