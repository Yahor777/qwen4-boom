#!/usr/bin/env python3
"""Two-sided shared-basis expert factorization pilot on activation_capture_c4 routed rows with unverified self-describing provenance."""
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
def load_expert(ts,layer,e):
 return tuple(torch.tensor(bf16_arr(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e]),dtype=torch.float32) for kind in ['gate','up','down'])
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def top_basis_cov(mats,left=True):
 # left covariance sum W W^T, right covariance sum W^T W; mass-weighted by caller
 dim=mats[0][0].shape[0 if left else 1];cov=torch.zeros(dim,dim)
 for w,mass in mats:cov+=mass*(w@w.T if left else w.T@w)
 return torch.linalg.eigh(cov).eigenvectors.flip(-1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=1024);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--ranks',default='128,192,256');ap.add_argument('--out',required=True);args=ap.parse_args()
 torch.set_num_threads(8)
 x,ids=load_act(args.activation_dump,args.layer,args.rows);n=len(x);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit=perm[:int(n*.75)];test=perm[int(n*.75):]
 ts={t.name:t for t in GGUFReader(args.teacher).tensors};rt=ts[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids[fit];fit_sel=sel[fit];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 teacher={};weights={};positions={};print('loading',len(used),flush=True)
 for e in used:
  teacher[e]=load_expert(ts,args.layer,e);pos=(ids==e).any(1).nonzero().reshape(-1);positions[e]=pos
  w=torch.zeros(n)
  for row in pos.tolist():w[row]=sel[row,int((ids[row]==e).nonzero()[0,0])]
  weights[e]=w
 # router-mass weighted covariance bases across all selected experts
 gs=[];us=[];ds=[]
 for e in used:
  g,u,d=teacher[e];m=mass[e].clamp_min(1e-12);gs.append((g,m));us.append((u,m));ds.append((d,m))
 bases={
  'hidden_in':top_basis_cov(gs+us,False), # r x input, common input latent for gate/up
  'gate_out':top_basis_cov(gs,True),
  'up_out':top_basis_cov(us,True),
  'down_out':top_basis_cov(ds,True),
  'down_in':top_basis_cov(ds,False),
 }
 print('bases ready',flush=True)
 def fullmix(src):
  out=torch.zeros(n,HID)
  for e in used:
   pos=positions[e]
   if len(pos):
    g,u,d=src[e];out.index_add_(0,pos,(expert_h(x[pos],g,u)@d.T)*weights[e][pos].unsqueeze(1))
  return out
 def rel(a,b):return (a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
 print('reference',flush=True);ref=fullmix(teacher)
 results={'selected_router_mass_fraction':float(mass[used].sum()/mass.sum()),'experts':len(used),'factorizations':{}}
 for rank in [int(z) for z in args.ranks.split(',') if z]:
  # two-sided: gate/up A(out x r) C(r x r) B(r x input), down likewise
  fac={};frob=[]
  B=bases['hidden_in'][:,:rank].T.contiguous();Ag=bases['gate_out'][:,:rank];Au=bases['up_out'][:,:rank];Ad=bases['down_out'][:,:rank];Bd=bases['down_in'][:,:rank].T.contiguous()
  for e in used:
   g,u,d=teacher[e]
   fac[e]=(Ag@(Ag.T@g@B.T)@B,Au@(Au.T@u@B.T)@B,Ad@(Ad.T@d@Bd.T)@Bd)
   frob.append(float(((g-fac[e][0]).norm()/g.norm())+((u-fac[e][1]).norm()/u.norm())+((d-fac[e][2]).norm()/d.norm())))
  y=fullmix(fac)
  # one-sided equal-core control: input-only rank for gate/up, output-only rank for down
  one={};frob1=[];r1=rank
  B1=bases['hidden_in'][:,:r1].T.contiguous();A1=bases['down_out'][:,:r1]
  for e in used:
   g,u,d=teacher[e];one[e]=(g@B1.T@B1,u@B1.T@B1,A1@A1.T@d);frob1.append(float(((g-one[e][0]).norm()/g.norm())+((u-one[e][1]).norm()/u.norm())+((d-one[e][2]).norm()/d.norm())))
  y1=fullmix(one)
  results['factorizations'][str(rank)]={
   'two_sided':{'train':float(rel(y[fit],ref[fit]).mean()),'test':float(rel(y[test],ref[test]).mean()),'mean_sum_matrix_rel_fro':sum(frob)/len(frob),'core_params_per_matrix':rank*rank},
   'one_sided_equal_rank_control':{'train':float(rel(y1[fit],ref[fit]).mean()),'test':float(rel(y1[test],ref[test]).mean()),'mean_sum_matrix_rel_fro':sum(frob1)/len(frob1),'core_params_per_matrix':rank*512},
  }
  print(rank,results['factorizations'][str(rank)],flush=True)
 out={'schema':'qwen4boom.shared-basis-factorization-pilot.v1','status':'FP32_LOCAL_MIXTURE_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':args.layer,'rows':n,'selection':'train router mass top experts','basis_init':'router-mass weighted covariance PCA, not learned yet','results':results}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
