"""MRCA first pilot: discrete mixed-precision allocation using exact signed mixture errors.
Real quantized hybrid L10 target; old surrogate captures; no BF16/full-model claim.
Train chunks0-2, validation3, heldout4. 16 selected experts, equal count of high recipe.
Only outputs retained; no GPU or inference or external downloads.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"): os.environ[k]="1"
import pathlib,sys,json,ctypes
sys.dont_write_bytecode=True
import numpy as np
class M(ctypes.Structure):
 _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
def avail():
 m=M();m.dwLength=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ullAvailPhys/2**30
if avail()<7: print("guard: available RAM too low",avail());sys.exit(0)
sys.path.insert(0,"E:/qwen4-boom-llama.cpp/gguf-py")
import gguf
P=pathlib.Path(__file__).parent
root=pathlib.Path("E:/qwen4-boom-final")
model=pathlib.Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
z=np.load(root/"results/phase9/causal_validation/compact_capture/layer10_expert_compact_capture.npz",allow_pickle=False)
x=z["hidden_inputs_to_routed_experts_f16"].astype(np.float32);seq=z["sequence_id"]
ids=z["recomputed_top8_ids"];prob=z["recomputed_top8_probs_normalized_f16"].astype(np.float32)
train=seq<3;val=seq==3;test=seq==4
mass=np.bincount(ids[train].ravel(),weights=prob[train].ravel(),minlength=256)
chosen=np.argsort(-mass,kind="stable")[:16]
r=gguf.GGUFReader(model);ts={t.name:t for t in r.tensors}
def load(e):
 t=ts["blk.10.ffn_gate_up_exps.weight"]; gu=gguf.dequantize(t.data[e],t.tensor_type).astype(np.float32)
 t=ts["blk.10.ffn_down_exps.weight"];d=gguf.dequantize(t.data[e],t.tensor_type).astype(np.float32)
 return [gu[:512].copy(),gu[512:].copy(),d.copy()]
def run(w,xx):
 g,u,d=w;a=xx@g.T;return ((a/(1+np.exp(-np.clip(a,-80,80))))*(xx@u.T))@d.T
def quant(w,qmax):
 a=w.reshape(-1,64);s=(np.max(np.abs(a),axis=1,keepdims=True)/qmax).clip(1e-12)
 for _ in range(3):
  q=np.clip(np.rint(a/s),-qmax,qmax);s=(np.sum(a*q,axis=1,keepdims=True)/np.sum(q*q,axis=1,keepdims=True).clip(1e-12)).clip(1e-12)
 s=s.astype(np.float16).astype(np.float32).clip(1e-12)
 return (np.clip(np.rint(a/s),-qmax,qmax)*s).reshape(w.shape)
Y=[];A=[];B=[]
for e in chosen:
 if avail()<6.5: print("guard stopped",avail());sys.exit(0)
 w=load(int(e));p=np.sum((ids==e)*prob,axis=1);ix=p>0
 ref=np.zeros((len(x),2048),dtype=np.float32);lo=ref.copy();hi=ref.copy()
 ref[ix]=run(w,x[ix])*p[ix,None]
 lo[ix]=run([quant(v,1) for v in w],x[ix])*p[ix,None]-ref[ix]
 hi[ix]=run([quant(v,3) for v in w],x[ix])*p[ix,None]-ref[ix]
 Y.append(ref);A.append(lo);B.append(hi)
Y=np.stack(Y).astype(np.float64);A=np.stack(A).astype(np.float64);B=np.stack(B).astype(np.float64)
delta=B-A;base=A.sum(0);ref=Y.sum(0)
# Equal size constraint: eight high / eight low. Minimize exact training SSE.
def err(sel,mask):
 a=base+delta[np.array(sel,dtype=int)].sum(0)
 return float(np.sum(a[mask]**2)/max(np.sum(ref[mask]**2),1e-20))
improve=np.sum((A[:,train]**2-B[:,train]**2),axis=(1,2))
ind=list(np.argsort(-improve)[:8]);freq=list(range(8))
def opt(start):
 s=set(start);rs=base[train]+delta[list(s)][:,train].sum(0)
 ds=delta[:,train];hist=[]
 for _ in range(40):
  best=(0.,None,None)
  for a in sorted(s):
   for b in sorted(set(range(16))-s):
    d=ds[b]-ds[a];m=float(2*np.sum(rs*d)+np.sum(d*d))
    if m<best[0]:best=(m,a,b)
  if best[1] is None:break
  _,a,b=best;s.remove(a);s.add(b);rs+=ds[b]-ds[a];hist.append(best[0])
 return sorted(s),hist
sel,hist=opt(ind)
# Exhaustive 12870 possibilities cheap using exact quadratic Gram objective.
import itertools
v=delta[:,train].reshape(16,-1);q=v@v.T;lin=2*v@base[train].ravel()
allsel=np.array(list(itertools.combinations(range(16),8)),dtype=np.int16)
scores=lin[allsel].sum(1)+q[allsel[:,:,None],allsel[:,None,:]].sum((1,2))
globalopt=allsel[int(scores.argmin())].tolist()
rng=np.random.default_rng(20261212);random=[rng.choice(16,8,replace=False).tolist() for _ in range(100)]
def result(s):
 return dict(high_experts=[int(chosen[i]) for i in s],train_nmse=err(s,train),val_nmse=err(s,val),test_nmse=err(s,test))
out={"scope":"Quantized hybrid expert functions as teacher, 16 selected of 256, incomplete mixture consistent across recipes; old surrogate activations, 54/18/18 rows if capture split equal, not BF16 or final model. Scalar symmetric 2/3bit proxies with FP16 scale per64, no persisted pack. Equal count eight high; exact exhaustive train objective vs independent ranking; no test selection. QAT not used.","rows":[int(train.sum()),int(val.sum()),int(test.sum())],"chosen":chosen.tolist(),"selected_mass_fraction_train":float(mass[chosen].sum()/mass.sum()),"frequency":result(freq),"independent":result(ind),"signed_swap":result(sel),"signed_exhaustive":result(globalopt),"all_high":result(list(range(16))),"all_low":result([]),"random_median":{"train_nmse":float(np.median([err(s,train) for s in random])),"val_nmse":float(np.median([err(s,val) for s in random])),"test_nmse":float(np.median([err(s,test) for s in random]))},"swap_train_sse_delta":hist,"guard_available_GiB_end":avail()}
(P/"mrca_discrete_pilot.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
