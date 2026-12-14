#!/usr/bin/env python3
"""Build train-only adaptive-width masks for Qwen4 experts."""
import argparse,json,struct,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
HID=2048;INTER=512;NEXP=256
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
def main():
 ap=argparse.ArgumentParser();ap.add_argument('bf16_unfused');ap.add_argument('activation_dump');ap.add_argument('--layers',default='0-39');ap.add_argument('--train-rows',type=int,default=1536);ap.add_argument('--out-bin',required=True);ap.add_argument('--out-json',required=True);args=ap.parse_args()
 torch.set_num_threads(4)
 if '-' in args.layers:a,b=map(int,args.layers.split('-'));layers=list(range(a,b+1))
 else:layers=[int(z) for z in args.layers.split(',')]
 r=GGUFReader(args.bf16_unfused);ts={t.name:t for t in r.tensors}
 entries=[];manifest={'schema':'qwen4boom.adaptive-width-masks.v1','status':'TRAIN_ONLY_MASKS_FOR_QUANTIZER_EXPERIMENT','train_rows':args.train_rows,'width_policy':{'top32':480,'next96':384,'measured_tail':320,'low_confidence_fallback':448,'min_hits_for_measured':16},'layers':{}}
 for layer in layers:
  x,ids=load_act(args.activation_dump,layer,args.train_rows);n=len(x)
  rt=ts[f'blk.{layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
  mass=torch.zeros(NEXP);hits=torch.zeros(NEXP,dtype=torch.long)
  for e in range(NEXP):
   m=ids==e;hits[e]=int(m.sum())
   if m.any():mass[e]=sel[m].sum()
  order=[int(z) for z in torch.argsort(mass,descending=True)]
  rank={e:i for i,e in enumerate(order)}
  linfo={'fallback_experts':0,'width_histogram':{},'mean_width':0.0,'zero_hit_experts':int((hits==0).sum())}
  for e in range(NEXP):
   # conservative fallback is explicit and marked; measured experts use activation/down importance
   if hits[e]>=16:width=480 if rank[e]<32 else (384 if rank[e]<128 else 320)
   else:width=448;linfo['fallback_experts']+=1
   tg=ts[f'blk.{layer}.ffn_gate_exps.weight'];tu=ts[f'blk.{layer}.ffn_up_exps.weight'];td=ts[f'blk.{layer}.ffn_down_exps.weight']
   d=torch.tensor(bf16_arr(td.data[e]),dtype=torch.float32)
   if hits[e]>=16:
    pos=(ids==e).any(1).nonzero().reshape(-1)
    g=torch.tensor(bf16_arr(tg.data[e]),dtype=torch.float32);u=torch.tensor(bf16_arr(tu.data[e]),dtype=torch.float32)
    xx=x[pos];ww=torch.zeros(len(pos))
    for j,row in enumerate(pos.tolist()):ww[j]=sel[row,int((ids[row]==e).nonzero()[0,0])]
    h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);imp=(((h*h)*ww.unsqueeze(1)).mean(0)*(d*d).mean(0)).cpu()
   else:
    # marked conservative fallback: retain channels with largest down-column energy rather than frequency-compressing them
    imp=(d*d).mean(0).cpu()
   idx=torch.argsort(imp,descending=True)[:width].sort().values.to(torch.int16).numpy().astype(np.uint16)
   entries.append((layer,e,width,idx));linfo['width_histogram'][str(width)]=linfo['width_histogram'].get(str(width),0)+1;linfo['mean_width']+=width/256
  manifest['layers'][str(layer)]=linfo
  print(layer,linfo,flush=True)
 with open(args.out_bin,'wb') as f:
  f.write(b'QWPRUNE1');f.write(struct.pack('<I',len(entries)))
  for layer,e,width,idx in entries:
   f.write(struct.pack('<III',layer,e,width));f.write(idx.tobytes())
 Path(args.out_json).parent.mkdir(parents=True,exist_ok=True);Path(args.out_json).write_text(json.dumps(manifest,indent=2)+'\n')
 print({'entries':len(entries),'out_bin':args.out_bin,'bytes':Path(args.out_bin).stat().st_size},flush=True)
if __name__=='__main__':main()
