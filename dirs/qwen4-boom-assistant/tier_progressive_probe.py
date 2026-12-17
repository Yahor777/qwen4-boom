"""Bounded read-only progressive shared vector codebook diagnostic.
Real existing hybrid Qwen4 packed layer10; teacher is quantized, not BF16.
Only two experts, one CPU thread, no model inference, no GPU, no downloads.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"): os.environ[k]="1"
import sys,json,pathlib,ctypes
sys.dont_write_bytecode=True
import numpy as np
from trace_budget import ROOT,parse,complete_rounds
P=pathlib.Path(__file__).parent
# Static tier placement from distinct source traces, train other two and test third.
files=sorted((ROOT/"results/boom_final/routing_traces_t4").glob("held*.mct"))
traces=[]
for f in files:
 d=parse(f); rr=complete_rounds(d); costs={l:sum(g["expert_component_bytes"]) for g in d["groups"] for l in g["layers"]}
 if rr: traces.append((f.name,np.array([[r["ids"] for r in row] for row in rr],dtype=np.int16),costs))
tier=[]
for name,rr,costs in traces:
 train=np.zeros(40*256)
 for n,r,c in traces:
  if n!=name: train+=np.bincount((r+np.arange(40)[None,:,None]*256).ravel(),minlength=10240)/len(r)
 keys=(rr+np.arange(40)[None,:,None]*256); size=np.repeat([costs[l] for l in range(40)],256)
 order=np.argsort(-train/size,kind="stable")
 for G,C in [(4,4),(4.5,4.5),(5,5),(5,5.5)]:
  place=np.zeros(10240,dtype=np.int8); rem=G*2**30
  for i in order:
   if size[i]<=rem: place[i]=1;rem-=size[i]
  rem=C*2**30
  for i in order:
   if not place[i] and size[i]<=rem: place[i]=2;rem-=size[i]
  v=place[keys]; bs=size[keys]; mg=(bs*(v==1)).sum(axis=(1,2))/1e6; mc=(bs*(v==2)).sum(axis=(1,2))/1e6; ms=(bs*(v==0)).sum(axis=(1,2))/1e6
  tier.append(dict(trace=name,rounds=len(rr),gpu_expert_GiB=G,cpu_expert_GiB=C,mean_gpu_MB=float(mg.mean()),mean_cpu_MB=float(mc.mean()),mean_ssd_MB=float(ms.mean()),p90_ssd_MB=float(np.quantile(ms,.9))))
print("TIER",json.dumps(tier),flush=True)
(P/"tier_partition_probe.json").write_text(json.dumps({"scope":"Static placement based on other two recorded traces; no eviction, prefetch, execution, or quality proof; capacities are expert-only; whole-expert bytes; routes may be teacher-forced; cost differs from current candidate; density greedy not exact variable-size optimum.", "rows":tier},indent=2))
# Guard on available system memory.
class M(ctypes.Structure):
 _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
def avail():
 m=M();m.dwLength=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ullAvailPhys/2**30
if avail()<7: print("VQ skipped, available RAM",avail());sys.exit(0)
sys.path.insert(0,"E:/qwen4-boom-llama.cpp/gguf-py")
import gguf
model=pathlib.Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
capture=ROOT/"results/phase9/causal_validation/compact_capture/layer10_expert_compact_capture.npz"
z=np.load(capture,allow_pickle=False); x=z["hidden_inputs_to_routed_experts_f16"].astype(np.float32);seq=z["sequence_id"];x=x[seq>=3]
r=gguf.GGUFReader(model);ts={t.name:t for t in r.tensors}; rng=np.random.default_rng(20261212)
def load(e):
 t=ts["blk.10.ffn_gate_up_exps.weight"]; gu=gguf.dequantize(t.data[e],t.tensor_type).astype(np.float32)
 t=ts["blk.10.ffn_down_exps.weight"];d=gguf.dequantize(t.data[e],t.tensor_type).astype(np.float32)
 return [gu[:512].copy(),gu[512:].copy(),d.copy()]
def run(w):
 g,u,d=w;a=x@g.T;return ((a/(1+np.exp(-np.clip(a,-80,80))))*(x@u.T))@d.T
def normalize(w,b):
 scale=np.sqrt(np.mean(w*w,axis=1,keepdims=True)).clip(1e-12).astype(np.float16).astype(np.float32)
 return (w/scale).reshape(-1,b),scale
def assign(a,c):
 out=np.empty(len(a),dtype=np.int32);cn=(c*c).sum(1)
 for i in range(0,len(a),2048):
  out[i:i+2048]=np.argmin(cn[None,:]-2*a[i:i+2048]@c.T,axis=1)
 return out
def fit(a,k=256):
 c=a[rng.choice(len(a),k,replace=False)].copy()
 for _ in range(5):
  ix=assign(a,c);s=np.zeros_like(c);np.add.at(s,ix,a);cnt=np.bincount(ix,minlength=k)
  good=cnt>0;c[good]=s[good]/cnt[good,None]
 return c.astype(np.float16).astype(np.float32)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
train=load(176);test=load(216);reference=run(test);rows=[]
for b in (16,8):
 if avail()<6.5: print("VQ stop guard",avail());break
 base=[];plus=[];idxbytes=0;scale_bytes=0;dictbytes=0
 for a,w in zip(train,test):
  aa,_=normalize(a,b);ww,s=normalize(w,b)
  samp=aa[rng.choice(len(aa),min(12000,len(aa)),replace=False)]
  cb=fit(samp); c1=assign(ww,cb); w0=cb[c1]
  res=samp-cb[assign(samp,cb)];cr=fit(res);c2=assign(ww-w0,cr)
  base.append(w0.reshape(w.shape)*s);plus.append((w0+cr[c2]).reshape(w.shape)*s)
  idxbytes+=len(c1);scale_bytes+=s.size*2;dictbytes+=cb.size*2
 for j,ws in [(1,base),(2,plus)]:
  nb=idxbytes*j+scale_bytes+dictbytes*j
  row=dict(block=b,books=j,bytes=nb,bpw=nb*8/sum(w.size for w in test),matrix_rel=[rel(a,w) for a,w in zip(ws,test)],function_rel=rel(run(ws),reference))
  rows.append(row);print("VQ",json.dumps(row),flush=True)
(P/"progressive_codebook_probe.json").write_text(json.dumps({"scope":"Two real quantized experts L10 hybrid GGUF. Codebooks learned only on expert176 weight vectors, expert216 encoded separately, evaluation on 36 historical held sequence hidden rows (not teacher BF16 and not same model routes). FP16 rounded codebooks/scales, uint8 index byte accounting including full dictionaries for single expert; no persisted pack or runtime. Greedy residual encoding, no task distillation. Only local diagnostic.","rows":rows},indent=2))
