#!/usr/bin/env python3
"""Export bounded layer10 BF16 tensors/activations for T4 shared-basis pilot."""
import sys,argparse
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
HID=2048

def bf16_torch(raw):
 u=np.asarray(raw).view(np.uint16)
 return torch.from_numpy(u.copy()).view(torch.bfloat16)
def load_ids(dump,layer):
 chunks=sorted(Path(dump).glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]));ids=[]
 for cp in chunks:
  ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','));raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8);arr=np.empty((ne1,ne0),dtype=np.int32)
  for row in range(ne1):
   base=row*nb1
   for j in range(ne0):arr[row,j]=np.frombuffer(raw[base+j*nb0:base+j*nb0+4],dtype=np.int32)[0]
  ids.append(arr)
 return np.concatenate(ids,axis=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dump',default='/home/ubuntu/models/activation_capture_c4');ap.add_argument('--rows',type=int,default=2048);ap.add_argument('--out',default='/home/ubuntu/models/layer10_shared_basis_t4_bundle.pt');ns=ap.parse_args()
 layer=10;dump=ns.dump;teacher='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf';out=ns.out
 x=np.memmap(Path(dump)/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID)[:ns.rows].copy();ids=load_ids(dump,layer)[:ns.rows].copy()
 xt=torch.tensor(x);idt=torch.tensor(ids,dtype=torch.long)
 r=GGUFReader(teacher);ts={t.name:t for t in r.tensors};router=torch.from_numpy(np.asarray(ts[f'blk.{layer}.ffn_gate_inp.weight'].data)).float()
 probs=torch.softmax(xt@router.T,1);sel=torch.gather(probs,1,idt);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 perm=torch.randperm(len(xt),generator=torch.Generator().manual_seed(991));fit=perm[:int(len(xt)*.75)];fit_ids=idt[fit];fit_sel=sel[fit]
 mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:64] if mass[int(z)]>0]
 experts={}
 for e in used:
  for kind in ['gate','up','down']:
   experts[f'{e}_{kind}']=bf16_torch(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e])
 obj={'schema':'qwen4boom.layer10-shared-basis-t4-bundle.v1','layer':layer,'x':xt,'ids':idt,'router':router,'used':used,'experts':experts,'note':'BF16 expert tensors and real teacher activations; bounded research bundle, no full model'}
 torch.save(obj,out)
 print(out,Path(out).stat().st_size,'experts',len(used),used[:12])
if __name__=='__main__':main()
