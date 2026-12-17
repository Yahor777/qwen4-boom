"""Lossless field-aware Q3_K diagnostic; small local reads, no full-model load.
Tests exact byte recovery, not approximate dequant equivalence.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):os.environ[k]="1"
import sys,ctypes,json,pathlib,zlib,lzma,math
sys.dont_write_bytecode=True
import numpy as np
class M(ctypes.Structure):
 _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
def avail():
 m=M();m.dwLength=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ullAvailPhys/2**30
if avail()<7:print("SKIP memory guard",avail());sys.exit(0)
sys.path.insert(0,"E:/qwen4-boom-llama.cpp/gguf-py")
import gguf
P=pathlib.Path(__file__).parent
model=pathlib.Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
r=gguf.GGUFReader(model);ts={t.name:t for t in r.tensors}
def decode(b):
 n=len(b);hm=b[:,:32];qs=b[:,32:96];sc=b[:,96:108]
 ls=(sc[:,:8].reshape(n,1,8)>>np.array([0,4],np.uint8).reshape(1,2,1)).reshape(n,16)&15
 hs=(sc[:,8:].reshape(n,1,4)>>np.array([0,2,4,6],np.uint8).reshape(1,4,1)).reshape(n,16)&3
 s=(ls|(hs<<4)).astype(np.int16)-32
 ql=(qs.reshape(n,2,1,32)>>np.array([0,2,4,6],np.uint8).reshape(1,1,4,1)).reshape(n,16,16)&3
 qh=(hm.reshape(n,1,1,32)>>np.arange(8,dtype=np.uint8).reshape(1,1,8,1)).reshape(n,16,16)&1
 q=(ql.astype(np.int16)-((qh^1)<<2)).astype(np.int8)
 return q,s
def H(c):
 c=np.asarray(c,dtype=np.float64);p=c[c>0]/c.sum();return float(-np.sum(p*np.log2(p)))
def xent(c,test):
 p=(c+0.5)/(c.sum(axis=-1,keepdims=True)+0.5*c.shape[-1]);return float(-np.sum(test*np.log2(p))/test.sum())
def stats(b):
 q,s=decode(b);n=len(b);v=(q+4).astype(np.int64)
 # actual integer q alphabet with conditional distribution by signed local scale
 cs=np.broadcast_to((s+32)[:,:,None],v.shape)
 cond=np.bincount((cs*8+v).ravel(),minlength=512).reshape(64,8)
 return np.bincount(v.ravel(),minlength=8),cond,np.bincount((s+32).ravel(),minlength=64),np.bincount(b[:,108:].copy().view(np.uint16).ravel(),minlength=65536)
samples=[]
for layer in (0,10,20,39):
 for kind in ("gate_up","down"):
  name=f"blk.{layer}.ffn_{kind}_exps.weight";t=ts.get(name)
  if t is None or t.tensor_type!=gguf.GGMLQuantizationType.Q3_K:continue
  for e in (20,176):
   if avail()<6.5:print("stop guard",avail());sys.exit(0)
   # Up to 1024 blocks per expert projection; sample only first rows, no full expert read.
   a=t.data[e];b=np.ascontiguousarray(a[:max(1,112640//a.shape[-1])]).view(np.uint8).reshape(-1,110)[:1024].copy()
   if not len(b):continue
   raw=b.tobytes();rows=[]
   for layout in ("raw","byte_columns","field_planes"):
    if layout=="raw":p=raw;back=lambda z:np.frombuffer(z,np.uint8).reshape(b.shape)
    elif layout=="byte_columns":p=b.T.copy().tobytes();back=lambda z:np.frombuffer(z,np.uint8).reshape(110,len(b)).T
    else:
     # Separate byte bit planes of each of the four physical fields; reversible.
     fields=[b[:,:32],b[:,32:96],b[:,96:108],b[:,108:]]
     p=b"".join(np.packbits(np.unpackbits(f,axis=1).T,axis=None).tobytes() for f in fields)
     def back(z):
      out=[];o=0
      for w in (32,64,12,2):
       v=np.frombuffer(z[o:o+len(b)*w],np.uint8);o+=len(b)*w
       out.append(np.packbits(np.unpackbits(v).reshape(w*8,len(b)).T,axis=1))
      return np.concatenate(out,axis=1)
    for codec,enc,dec in (("zlib9",lambda v:zlib.compress(v,9),zlib.decompress),("xz1",lambda v:lzma.compress(v,preset=1),lzma.decompress)):
     c=enc(p);assert np.array_equal(back(dec(c)),b)
     rows.append({"layout":layout,"codec":codec,"bytes":len(c)})
   v,cond,s,d=stats(b)
   samples.append((layer,kind,e,len(raw),rows,v,cond,s,d))
out=[]
for kind in ("gate_up","down"):
 a=[s for s in samples if s[1]==kind];train=[s for s in a if s[2]==20];test=[s for s in a if s[2]==176]
 if not train or not test:continue
 S=lambda rows,i:np.sum([r[i] for r in rows],axis=0)
 raw=sum(r[3] for r in test)
 ratios={}
 for lay in ("raw","byte_columns","field_planes"):
  for c in ("zlib9","xz1"):
   ratios[lay+"/"+c]=sum(x["bytes"] for r in test for x in r[4] if x["layout"]==lay and x["codec"]==c)/raw
 xq=xent(S(train,5),S(test,5));xc=xent(S(train,6),S(test,6))
 # Cross entropy of independent q, scale, d. d uses 16-bit fallback in theoretical budget.
 xs=xent(S(train,7),S(test,7))
 out.append({"projection":kind,"heldout_raw_bytes":raw,"heldout_blocks":raw//110,"ratios_exact_roundtrip":ratios,"heldout_q_entropy":H(S(test,5)),"q_crossentropy_unconditional_bpw":xq,"q_crossentropy_conditioned_scale_bpw":xc,"scale_crossentropy_bits_per_scale":xs,"modeled_bits_per_weight_before_headers":xc+xs/16+16/256,"raw_bits_per_weight":3.4375})
report={"scope":"Current hybrid GGUF Q3_K expert samples, layers 0/10/20/39, expert20 train distribution, expert176 heldout, first 1024 blocks/projection. No full model reads, no runtime. All codec variants byte-exact. Cross entropy is code-length estimate for specific statistical model, not fundamental lower bound or actual pack. Headers and distribution tables excluded from estimate. No new data downloads. Test not exhaustive.","sample_count":len(samples),"read_bytes":sum(s[3] for s in samples),"results":out,"available_end_GiB":avail()}
(P/"q3k_field_entropy_probe.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
