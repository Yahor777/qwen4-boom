import sys,json,hashlib,os
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from inspect_qcap import iter_qcap,sha256_file
root='/home/ubuntu/boom_raw_artifacts_b65086/kv_crosslayer_capture'
layers=[3,7,11]

def load(kind,l):
 p=f'{root}/{kind}-{l}.qcap';r=list(iter_qcap(p))[1];a=r['array'][0,0]
 return a,p
out={'schema':'qwen4boom.kv-crosslayer-redundancy-screen.v1','status':'BOUNDED_ACTIVATION_STATISTICS_NOT_DOWNSTREAM_QUALITY; ZERO_SHOT_NEGATIVE; DOES_NOT_FALSIFY_TRAINED_CLA','capture_dir':root,'layers':layers,'metrics':{}}
data={}
for kind in ('Kcur','Vcur'):
 for l in layers:
  a,p=load(kind,l);data[(kind,l)]=a
  out.setdefault('files',[]).append({'path':p,'sha256':sha256_file(p),'shape':list(a.shape)})
for kind in ('Kcur','Vcur'):
 km={}
 # split flattened 2 heads x 256 and metrics all/head-specific
 for a_l,a_h in [(3,7),(3,11),(7,11)]:
  x=data[(kind,a_l)];y=data[(kind,a_h)]
  xn=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12);yn=y/(np.linalg.norm(y,axis=1,keepdims=True)+1e-12)
  cos=(xn*yn).sum(1)
  # adjacent-position self similarity baseline, measuring whether cross-layer is meaningfully above trivial temporal smoothness
  cos_shift=(xn[:-1]*xn[1:]).sum(1)
  # ridge map x->y train first half, eval second half, per flattened vector
  nt=x.shape[0];h=nt//2
  X=np.concatenate([x[:h],np.ones((h,1),dtype=np.float32)],axis=1)
  lam=1e-2
  W=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1],dtype=np.float32),X.T@y[:h])
  Xe=np.concatenate([x[h:],np.ones((nt-h,1),dtype=np.float32)],axis=1)
  pred=Xe@W;err=pred-y[h:]
  rel=np.linalg.norm(err,axis=1)/(np.linalg.norm(y[h:],axis=1)+1e-12)
  km[f'{a_l}_to_{a_h}']={
   'same_token_cosine_mean':float(cos.mean()),'same_token_cosine_p10':float(np.percentile(cos,10)),'same_token_cosine_p90':float(np.percentile(cos,90)),
   'within_layer_adjacent_cosine_mean_reference':float(cos_shift.mean()),
   'ridge_map_eval_rell2_mean':float(rel.mean()),'ridge_map_eval_rell2_p90':float(np.percentile(rel,90)),
     }
 out['metrics'][kind]=km
print(json.dumps(out,indent=2))
