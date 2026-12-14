#!/usr/bin/env python3
"""Jointly train a bounded two-sided shared-basis expert factorization pilot."""
import argparse,json,sys,time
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
def dense_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def fact_mm(x,a,c,b):
 # row x @ (a c b).T, with a:out x r, c:r x r, b:r x in
 return ((x@b.T)@c.T)@a.T
def top_cov(mats,left):
 dim=mats[0][0].shape[0 if left else 1];cov=torch.zeros(dim,dim)
 for w,mass in mats:cov+=mass*(w@w.T if left else w.T@w)
 return torch.linalg.eigh(cov).eigenvectors.flip(-1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=2048);ap.add_argument('--experts',type=int,default=32);ap.add_argument('--rank',type=int,default=128);ap.add_argument('--epochs',type=int,default=100);ap.add_argument('--lr',type=float,default=3e-3);ap.add_argument('--aux',type=float,default=0.15);ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');ap.add_argument('--seed',type=int,default=991);ap.add_argument('--out',required=True);ap.add_argument('--checkpoint',default='');args=ap.parse_args()
 torch.manual_seed(args.seed);dev=torch.device(args.device)
 if dev.type=='cpu':torch.set_num_threads(8)
 x_cpu,ids_cpu=load_act(args.activation_dump,args.layer,args.rows);n=len(x_cpu);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit_cpu=perm[:int(n*.75)];test_cpu=perm[int(n*.75):]
 ts={t.name:t for t in GGUFReader(args.teacher).tensors};rt=ts[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x_cpu@router.T,1);sel=torch.gather(probs,1,ids_cpu);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids_cpu[fit_cpu];fit_sel=sel[fit_cpu];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 teacher={};weights_cpu={};pos_cpu={};print('loading experts',len(used),flush=True)
 for e in used:
  teacher[e]=load_expert(ts,args.layer,e);pos=(ids_cpu==e).any(1).nonzero().reshape(-1);pos_cpu[e]=pos
  w=torch.zeros(n)
  for row in pos.tolist():w[row]=sel[row,int((ids_cpu[row]==e).nonzero()[0,0])]
  weights_cpu[e]=w
 def exact_mixture(rows):
  xx=x_cpu[rows];out=torch.zeros(len(rows),HID)
  for e in used:
   # positions in full rows subset
   subpos=[]
   for j,gr in enumerate(rows.tolist()):
    if (ids_cpu[gr]==e).any():subpos.append(j)
   if not subpos:continue
   sp=torch.tensor(subpos,dtype=torch.long);g,u,d=teacher[e];ww=torch.zeros(len(rows))
   for j in subpos:
    gr=int(rows[j]);ww[j]=sel[gr,int((ids_cpu[gr]==e).nonzero()[0,0])]
   out.index_add_(0,sp,(dense_h(xx[sp],g,u)@d.T)*ww[sp].unsqueeze(1))
  return out
 print('teacher reference',flush=True);ref_fit=exact_mixture(fit_cpu);ref_test=exact_mixture(test_cpu)
 # PCA initialization, deliberately marked as initialization rather than a proposed final method
 gs=[];us=[];ds=[]
 for e in used:
  g,u,d=teacher[e];m=mass[e].clamp_min(1e-12);gs.append((g,m));us.append((u,m));ds.append((d,m))
 r=args.rank
 Bin0=top_cov(gs+us,False)[:,:r].T.contiguous().to(dev)
 Ag0=top_cov(gs,True)[:,:r].contiguous().to(dev);Au0=top_cov(us,True)[:,:r].contiguous().to(dev)
 Bd0=top_cov(ds,False)[:,:r].T.contiguous().to(dev);Ad0=top_cov(ds,True)[:,:r].contiguous().to(dev)
 params={
  'B_in':torch.nn.Parameter(Bin0.clone()),'A_gate':torch.nn.Parameter(Ag0.clone()),'A_up':torch.nn.Parameter(Au0.clone()),'B_down':torch.nn.Parameter(Bd0.clone()),'A_down':torch.nn.Parameter(Ad0.clone())
 }
 for e in used:
  g,u,d=teacher[e]
  params[f'Cg{e}']=torch.nn.Parameter((Ag0.cpu().T@g@Bin0.cpu().T).to(dev))
  params[f'Cu{e}']=torch.nn.Parameter((Au0.cpu().T@u@Bin0.cpu().T).to(dev))
  params[f'Cd{e}']=torch.nn.Parameter((Ad0.cpu().T@d@Bd0.cpu().T).to(dev))
 plist=list(params.values());opt=torch.optim.Adam(plist,lr=args.lr)
 x=x_cpu.to(dev);ids=ids_cpu.to(dev);fit=fit_cpu.to(dev);test=test_cpu.to(dev);ref_fit_dev=ref_fit.to(dev);ref_test_dev=ref_test.to(dev)
 # precompute per-expert row positions, router weights and exact weighted expert targets
 pre={}
 for e in used:
  entry={}
  g,u,d=teacher[e]
  for name,rows in [('fit',fit_cpu),('test',test_cpu)]:
   sub=[];wv=[]
   for j,gr in enumerate(rows.tolist()):
    hit=(ids_cpu[gr]==e).nonzero()
    if len(hit):sub.append(j);wv.append(float(sel[gr,int(hit[0,0])]))
   sp_cpu=torch.tensor(sub,dtype=torch.long)
   if len(sp_cpu):
    rr=rows[sp_cpu];ww=torch.tensor(wv,dtype=torch.float32)
    target=(dense_h(x_cpu[rr],g,u)@d.T)*ww.unsqueeze(1)
   else:
    target=torch.zeros(0,HID)
   entry[name]=(torch.tensor(sub,dtype=torch.long,device=dev),torch.tensor(wv,dtype=torch.float32,device=dev),target.to(dev))
  pre[e]=entry
 def forward(rows):
  xb=x[rows];z=xb@params['B_in'].T;out=torch.zeros(len(rows),HID,device=dev)
  subset='fit' if len(rows)==len(fit) and bool((rows==fit).all()) else ('test' if len(rows)==len(test) and bool((rows==test).all()) else None)
  for e in used:
   sp,w,_target=pre[e][subset]
   if len(sp)==0:continue
   zz=z[sp]
   hg=fact_mm(zz,params['A_gate'],params[f'Cg{e}'],torch.eye(r,device=dev))
   hu=fact_mm(zz,params['A_up'],params[f'Cu{e}'],torch.eye(r,device=dev))
   h=torch.nn.functional.silu(hg)*hu
   yz=((h@params['B_down'].T)@params[f'Cd{e}'].T)@params['A_down'].T
   out.index_add_(0,sp,yz*w.unsqueeze(1))
  return out
 # The identity-B trick above is mathematically wrong for gate/up because z is already in latent space.
 # Correct specialized forward: z @ C.T @ A.T.
 def forward_correct(rows):
  xb=x[rows];z=xb@params['B_in'].T;out=torch.zeros(len(rows),HID,device=dev)
  subset='fit' if len(rows)==len(fit) and bool((rows==fit).all()) else ('test' if len(rows)==len(test) and bool((rows==test).all()) else None)
  for e in used:
   sp,w,_target=pre[e][subset]
   if len(sp)==0:continue
   zz=z[sp]
   hg=(zz@params[f'Cg{e}'].T)@params['A_gate'].T
   hu=(zz@params[f'Cu{e}'].T)@params['A_up'].T
   h=torch.nn.functional.silu(hg)*hu
   yz=((h@params['B_down'].T)@params[f'Cd{e}'].T)@params['A_down'].T
   out.index_add_(0,sp,yz*w.unsqueeze(1))
  return out
 def relmean(y,ref):return (y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)
 def eval_rel(rows,ref):
  with torch.no_grad():return float(relmean(forward_correct(rows),ref).mean())
 base_train=eval_rel(fit,ref_fit_dev);base_test=eval_rel(test,ref_test_dev);print('initial',base_train,base_test,flush=True)
 hist=[];t0=time.time()
 denom_fit=(ref_fit_dev*ref_fit_dev).sum(dim=1).mean().clamp_min(1e-20)
 for ep in range(1,args.epochs+1):
  opt.zero_grad(set_to_none=True);y=forward_correct(fit)
  lm=((y-ref_fit_dev)*(y-ref_fit_dev)).sum(dim=1).mean()/denom_fit
  loss=lm
  if args.aux:
   aux=0.0;cnt=0
   for e in used:
    sp,w,target=pre[e]['fit']
    if len(sp)<2:continue
    xb=x[fit][sp];z=xb@params['B_in'].T
    hg=(z@params[f'Cg{e}'].T)@params['A_gate'].T;hu=(z@params[f'Cu{e}'].T)@params['A_up'].T
    h=torch.nn.functional.silu(hg)*hu;yz=((h@params['B_down'].T)@params[f'Cd{e}'].T)@params['A_down'].T
    den=(target*target).sum(dim=1).mean().clamp_min(1e-20);aux=aux+((yz*w.unsqueeze(1)-target)*(yz*w.unsqueeze(1)-target)).sum(dim=1).mean()/den;cnt+=1
   if cnt:loss=loss+args.aux*aux/cnt
  loss.backward();opt.step()
  if ep==1 or ep%10==0 or ep==args.epochs:
   tr=eval_rel(fit,ref_fit_dev);te=eval_rel(test,ref_test_dev);hist.append({'epoch':ep,'loss':float(loss.detach().cpu()),'mixture_nmse':float(lm.detach().cpu()),'train_rel':tr,'test_rel':te,'elapsed':time.time()-t0});print(hist[-1],flush=True)
 final={'initial_train_rel':base_train,'initial_test_rel':base_test,'final_train_rel':hist[-1]['train_rel'],'final_test_rel':hist[-1]['test_rel'],'history':hist}
 if args.checkpoint:
  torch.save({'params':{k:v.detach().cpu() for k,v in params.items()},'used':used,'rank':r,'layer':args.layer},args.checkpoint)
 out={'schema':'qwen4boom.shared-basis-joint-training-pilot.v1','status':'FP32_LAYERWISE_TRAINING_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':args.layer,'rows':n,'experts':len(used),'rank':r,'selection':'train router mass','objective':'mixture NMSE + optional normalized expert auxiliary; original top8 routing fixed','results':final,'selected_router_mass_fraction':float(mass[used].sum()/mass.sum())}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
