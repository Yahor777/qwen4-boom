#!/usr/bin/env python3
"""Jointly train latent shared-basis SwiGLU experts on activation_capture_c4 routed rows with unverified self-describing provenance."""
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
def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)
def eig_basis(cov,r,rows=True):
 v=torch.linalg.eigh(cov).eigenvectors.flip(-1)[:,:r]
 return v.T.contiguous() if rows else v.contiguous()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('teacher');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--rows',type=int,default=2048);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--rx',type=int,default=256);ap.add_argument('--rh',type=int,default=256);ap.add_argument('--ry',type=int,default=256);ap.add_argument('--epochs',type=int,default=200);ap.add_argument('--lr',type=float,default=3e-3);ap.add_argument('--aux',type=float,default=0.15);ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');ap.add_argument('--out',required=True);ap.add_argument('--checkpoint',default='');args=ap.parse_args()
 dev=torch.device(args.device);torch.manual_seed(991)
 if dev.type=='cpu':torch.set_num_threads(12)
 x_cpu,ids_cpu=load_act(args.activation_dump,args.layer,args.rows);n=len(x_cpu);perm=torch.randperm(n,generator=torch.Generator().manual_seed(991));fit_cpu=perm[:int(n*.75)];test_cpu=perm[int(n*.75):]
 ts={t.name:t for t in GGUFReader(args.teacher).tensors};rt=ts[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.from_numpy(np.asarray(rt.data)).float();probs=torch.softmax(x_cpu@router.T,1);sel=torch.gather(probs,1,ids_cpu);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
 fit_ids=ids_cpu[fit_cpu];fit_sel=sel[fit_cpu];mass=torch.zeros(256)
 for e in range(256):
  m=fit_ids==e
  if m.any():mass[e]=fit_sel[m].sum()
 used=[int(z) for z in torch.argsort(mass,descending=True)[:args.experts] if mass[int(z)]>0]
 teacher={};print('loading experts',len(used),flush=True)
 for e in used:teacher[e]=load_expert(ts,args.layer,e)
 # Build exact weighted expert targets once. This also fixes the original top8 routing.
 pre={};ref={'fit':torch.zeros(len(fit_cpu),HID),'test':torch.zeros(len(test_cpu),HID)}
 covh=torch.zeros(INTER,INTER);covy=torch.zeros(HID,HID)
 for e in used:
  g,u,d=teacher[e];entry={}
  for name,rows in [('fit',fit_cpu),('test',test_cpu)]:
   sub=[];wv=[]
   for j,gr in enumerate(rows.tolist()):
    hit=(ids_cpu[gr]==e).nonzero()
    if len(hit):sub.append(j);wv.append(float(sel[gr,int(hit[0,0])]))
   sp=torch.tensor(sub,dtype=torch.long)
   if len(sp):
    rr=rows[sp];ww=torch.tensor(wv,dtype=torch.float32);h=expert_h(x_cpu[rr],g,u);target=(h@d.T)*ww.unsqueeze(1)
    ref[name].index_add_(0,sp,target)
    if name=='fit':
     hs=h*ww.sqrt().unsqueeze(1);covh+=hs.T@hs;covy+=target.T@target
   else:ww=torch.zeros(0);target=torch.zeros(0,HID)
   entry[name]=(sp,ww,target)
  pre[e]=entry
 print('references ready',flush=True)
 covx=x_cpu[fit_cpu].T@x_cpu[fit_cpu]
 Bx0=eig_basis(covx,args.rx,True)       # rx x input
 H0=eig_basis(covh,args.rh,True)        # rh x expert-hidden
 Ay0=eig_basis(covy,args.ry,False)      # output x ry
 params={'Bx':torch.nn.Parameter(Bx0.to(dev)),'Ay':torch.nn.Parameter(Ay0.to(dev))}
 for e in used:
  g,u,d=teacher[e]
  params[f'Cg{e}']=torch.nn.Parameter((H0@g@Bx0.T).to(dev))
  params[f'Cu{e}']=torch.nn.Parameter((H0@u@Bx0.T).to(dev))
  params[f'Cd{e}']=torch.nn.Parameter((Ay0.T@d@H0.T).to(dev))
 x=x_cpu.to(dev);fit=fit_cpu.to(dev);test=test_cpu.to(dev)
 for e in used:
  for name in ['fit','test']:
   sp,ww,target=pre[e][name];pre[e][name]=(sp.to(dev),ww.to(dev),target.to(dev))
 ref_fit=ref['fit'].to(dev);ref_test=ref['test'].to(dev)
 def forward(rows,subset):
  z=x[rows]@params['Bx'].T;out=torch.zeros(len(rows),HID,device=dev)
  for e in used:
   sp,w,_=pre[e][subset]
   if len(sp)==0:continue
   zz=z[sp];hg=zz@params[f'Cg{e}'].T;hu=zz@params[f'Cu{e}'].T
   h=torch.nn.functional.silu(hg)*hu
   yz=(h@params[f'Cd{e}'].T)@params['Ay'].T
   out.index_add_(0,sp,yz*w.unsqueeze(1))
  return out
 def relmean(y,ref):return (y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)
 def eval_rel(rows,ref,subset):
  with torch.no_grad():return float(relmean(forward(rows,subset),ref).mean())
 base_train=eval_rel(fit,ref_fit,'fit');base_test=eval_rel(test,ref_test,'test');print('initial',base_train,base_test,flush=True)
 opt=torch.optim.Adam(list(params.values()),lr=args.lr);hist=[];t0=time.time();denom=(ref_fit*ref_fit).sum(dim=1).mean().clamp_min(1e-20)
 for ep in range(1,args.epochs+1):
  opt.zero_grad(set_to_none=True);y=forward(fit,'fit');lm=((y-ref_fit)*(y-ref_fit)).sum(dim=1).mean()/denom;loss=lm
  if args.aux:
   aux=0.0;cnt=0;z=x[fit]@params['Bx'].T
   for e in used:
    sp,w,target=pre[e]['fit']
    if len(sp)<2:continue
    zz=z[sp];hg=zz@params[f'Cg{e}'].T;hu=zz@params[f'Cu{e}'].T;h=torch.nn.functional.silu(hg)*hu;yz=(h@params[f'Cd{e}'].T)@params['Ay'].T;yz=yz*w.unsqueeze(1)
    den=(target*target).sum(dim=1).mean().clamp_min(1e-20);aux=aux+((yz-target)*(yz-target)).sum(dim=1).mean()/den;cnt+=1
   if cnt:loss=loss+args.aux*aux/cnt
  loss.backward();opt.step()
  if ep==1 or ep%10==0 or ep==args.epochs:
   tr=eval_rel(fit,ref_fit,'fit');te=eval_rel(test,ref_test,'test');hist.append({'epoch':ep,'loss':float(loss.detach().cpu()),'mixture_nmse':float(lm.detach().cpu()),'train_rel':tr,'test_rel':te,'elapsed':time.time()-t0});print(hist[-1],flush=True)
 result={'initial_train_rel':base_train,'initial_test_rel':base_test,'final_train_rel':hist[-1]['train_rel'],'final_test_rel':hist[-1]['test_rel'],'history':hist}
 if args.checkpoint:torch.save({'params':{k:v.detach().cpu() for k,v in params.items()},'used':used,'rx':args.rx,'rh':args.rh,'ry':args.ry,'layer':args.layer},args.checkpoint)
 out={'schema':'qwen4boom.latent-shared-experts-training-pilot.v1','status':'FP32_LAYERWISE_LATENT_DISTILLATION_DIAGNOSTIC_NOT_DEPLOYABLE_PROOF','layer':args.layer,'rows':n,'experts':len(used),'dims':{'rx':args.rx,'rh':args.rh,'ry':args.ry},'selection':'train router mass','routing':'original top8 fixed','basis_initialization':'activation/output covariance PCA plus joint distillation','core_params_per_expert':2*args.rh*args.rx+args.ry*args.rh,'results':result,'selected_router_mass_fraction':float(mass[used].sum()/mass.sum())}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
