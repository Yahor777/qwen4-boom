#!/usr/bin/env python3
"""Activation-weighted expert width pruning pilot on activation_capture_c4 routed rows with unverified self-describing provenance."""
import argparse,json,sys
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
def load_act(dump,layer,max_rows):
 x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID).copy();ids=load_ids(dump,layer);n=min(len(x),len(ids),max_rows)
 return torch.tensor(x[:n]),torch.tensor(ids[:n],dtype=torch.long)
def tensors(path):
 r=GGUFReader(path);return {t.name:t for t in r.tensors}
def load_expert(ts,layer,e):
 out=[]
 for kind in ['gate','up','down']:
  t=ts[f'blk.{layer}.ffn_{kind}_exps.weight'];out.append(torch.tensor(bf16_arr(t.data[e]),dtype=torch.float32))
 return tuple(out)
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=512);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--widths',default='448,384,320,256');ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 x,ids=load_act(args.activation_dump,args.layer,args.rows);n=len(x);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
 ts=tensors(args.teacher);rt=ts[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 teacher={};weights={};positions={};imp={};print('loading experts',len(used),flush=True)
 for i,e in enumerate(used):
  teacher[e]=load_expert(ts,args.layer,e)
  pos=(ids==e).any(1).nonzero().reshape(-1);positions[e]=pos
  w=torch.zeros(n)
  for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
  weights[e]=w
  # activation/down importance is computed only on rows in the fit split
  fitpos=(ids[fit]==e).any(1).nonzero().reshape(-1)
  if len(fitpos):
   rows=fit[fitpos];g,u,d=teacher[e];h=expert_h(x[rows],g,u);ww=weights[e][rows].unsqueeze(1)
   h2=((h*h)*ww).mean(0);col=(d*d).mean(0);imp[e]=(h2*col).cpu()
  else:imp[e]=torch.zeros(INTER)
 def mixture(width_of=None,random_control=False):
  out=torch.zeros(n,HID)
  gen=torch.Generator().manual_seed(1234)
  for e in used:
   pos=positions[e]
   if not len(pos):continue
   g,u,d=teacher[e]
   if width_of is not None:
    width=width_of(e)
    if random_control:idx=torch.randperm(INTER,generator=gen)[:width].sort().values
    else:idx=torch.argsort(imp[e],descending=True)[:width].sort().values
    g=g[idx];u=u[idx];d=d[:,idx]
   h=expert_h(x[pos],g,u);out.index_add_(0,pos,(h@d.T)*weights[e][pos].unsqueeze(1))
  return out
 def rel(a,b):return (a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
 print('reference',flush=True);ref=mixture(None)
 results={'full_width':{'train':0.0,'test':0.0,'mean_width':512}}
 for width in [int(z) for z in args.widths.split(',') if z]:
  y=mixture(lambda e,w=width:w);results[f'importance_width{width}']={'train':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean()),'mean_width':width}
  yr=mixture(lambda e,w=width:w,True);results[f'random_width{width}']={'train':float(rel(yr[fit],ref[fit]).mean()),'test':float(rel(yr[test],ref[test]).mean()),'mean_width':width}
  print(width,results[f'importance_width{width}'],results[f'random_width{width}'],flush=True)
 # equal-average-width adaptive control: top half of selected experts wider, tail narrower
 for meanw in [384,320]:
  wide=min(512,int(meanw*1.25));narrow=max(64,int(meanw*.75))
  cutoff=max(1,len(used)//2)
  def policy(e,wide=wide,narrow=narrow,cutoff=cutoff):return wide if e in used[:cutoff] else narrow
  y=mixture(policy);actual=sum(policy(e) for e in used)/len(used)
  results[f'adaptive_mean{meanw}_wide{wide}_narrow{narrow}']={'train':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean()),'mean_width':actual,'wide':wide,'narrow':narrow}
 out={'schema':'qwen4boom.adaptive-width-prune-pilot.v1','status':'BF16_WIDTH_PRUNING_DIAGNOSTIC_NOT_QUANTIZED_DOWNSTREAM_PROOF','layer':args.layer,'rows':n,'experts':len(used),'importance':'train-only weighted E[h^2]*mean(W_down_column^2)','results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
