#!/usr/bin/env python3
"""Compute routing/importance statistics from activation_capture_c4 routed rows with unverified self-describing provenance."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
HID=2048

def bf16_arr(raw):return (np.asarray(raw).view(np.uint16).astype(np.uint32)<<16).view(np.float32)
def load_ids(dump,layer):
 dump=Path(dump);chunks=sorted(dump.glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]));out=[]
 for cp in chunks:
  ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','));raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8);arr=np.empty((ne1,ne0),dtype=np.int32)
  for row in range(ne1):arr[row]=np.frombuffer(raw[row*nb1:row*nb1+ne0*nb0],dtype=np.uint8).view(np.int32)[:ne0]
  out.append(arr)
 return np.concatenate(out,axis=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('bf16_gguf');ap.add_argument('activation_dump');ap.add_argument('--out',required=True);ap.add_argument('--layers',default='0-39');args=ap.parse_args()
 if '-' in args.layers:
  a,b=map(int,args.layers.split('-'));layers=list(range(a,b+1))
 else:layers=[int(x) for x in args.layers.split(',')]
 r=GGUFReader(args.bf16_gguf);ts={t.name:t for t in r.tensors};all_layers={}
 torch.set_num_threads(4)
 for layer in layers:
  x=np.memmap(Path(args.activation_dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)
  ids=load_ids(args.activation_dump,layer);n=min(len(x),len(ids));x=torch.tensor(np.asarray(x[:n]));ids=torch.tensor(ids[:n],dtype=torch.long)
  rt=ts[f'blk.{layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float()
  probs=torch.softmax(x@router.T,dim=1);sel=torch.gather(probs,1,ids)
  rows=[]
  for e in range(256):
   mask=(ids==e)
   count=int(mask.sum());rows_t=(mask.any(1).nonzero().reshape(-1))
   if count:
    vals=sel[mask];rows.append({'expert':e,'assignments':count,'rows':int(len(rows_t)),'router_prob_sum':float(vals.sum()),'router_prob_sq_sum':float((vals*vals).sum()),'router_prob_mean_conditional':float(vals.mean()),'router_prob_max':float(vals.max())})
   else:rows.append({'expert':e,'assignments':0,'rows':0,'router_prob_sum':0.0,'router_prob_sq_sum':0.0,'router_prob_mean_conditional':0.0,'router_prob_max':0.0})
  total=sum(r['router_prob_sum'] for r in rows) or 1
  for r in rows:r['router_mass_fraction']=r['router_prob_sum']/total
  missing=[r for r in rows if r['assignments']==0]
  all_layers[str(layer)]={'rows':n,'experts':rows,'zero_assignment_experts':len(missing),'note':'missing importance is explicit zero-count evidence, not compressed fallback'}
  print(layer,n,'zero',len(missing),flush=True)
 out={'schema':'qwen4boom.expert-router-importance.v1','status':'ALLOCATOR_INPUT_STATISTICS_NOT_QUALITY_ALLOCATION','source_model':args.bf16_gguf,'activation_dump':args.activation_dump,'layers':all_layers}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
 print(args.out)
if __name__=='__main__':main()
