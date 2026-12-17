"""Bounded neuron-gauge and permutation diagnostic, real Q3D6 packed layer10.
Inputs from older surrogate capture; NOT a BF16 teacher or full-model evaluation.
Only 4 experts, ~5.4MB packed reads; one BLAS thread; no model execution/runtime edits.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import sys, json, pathlib, hashlib, collections
sys.dont_write_bytecode=True
import numpy as np
sys.path.insert(0,"E:/qwen4-boom-llama.cpp/gguf-py")
import gguf
root=pathlib.Path("E:/qwen4-boom-final")
model=pathlib.Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf")
capture=root/"results/phase9/causal_validation/compact_capture/layer10_expert_compact_capture.npz"
rng=np.random.default_rng(20261212)
z=np.load(capture,allow_pickle=False)
x=z["hidden_inputs_to_routed_experts_f16"].astype(np.float32)
seq=z["sequence_id"]; ids=z["captured_top8_ids"]
p=z["recomputed_top8_probs_normalized_f16"].astype(np.float32)
all_ids=z["ordered_routing_sequence_ids_recomputed_all_positions"]
all_probs=z["ordered_routing_sequence_probs_normalized_f16"].astype(np.float32)
assert all_ids.shape==all_probs.shape==(2560,8)
# Five 512-position chunks; hold out last two, use top-frequency anchor and its
# three strongest co-activated peers selected on first three chunks only.
train=all_ids[:1536]; counts=np.bincount(train.ravel(),minlength=256)
anchor=int(counts.argmax())
peers=np.bincount(train[np.any(train==anchor,axis=1)].ravel(),minlength=256)
peers[anchor]=-1
selected=[anchor,*map(int,np.argsort(-peers,kind="stable")[:3])]
# Router mass vs frequency based hot set; not a quality measure.
freq=counts
mass=np.bincount(train.ravel(),weights=all_probs[:1536].ravel(),minlength=256)
route=[]
for k in (16,32,48,64,96,128):
    for name,metric in (("frequency",freq),("router_mass",mass)):
        hot=np.argsort(-metric,kind="stable")[:k]
        mask=np.isin(all_ids[1536:],hot)
        probs=all_probs[1536:]
        route.append({"hot":k,"policy":name,"heldout_hit_fraction":float(mask.mean()),"heldout_router_mass_fraction":float((probs*mask).sum()/probs.sum()),"heldout_full_top8_fraction":float(mask.all(axis=1).mean())})
print("selected",selected,"capture sequences",np.unique(seq).tolist(),flush=True)
r=gguf.GGUFReader(model)
tmap={t.name:t for t in r.tensors}
def load(e):
    gu=gguf.dequantize(tmap["blk.10.ffn_gate_up_exps.weight"].data[e],tmap["blk.10.ffn_gate_up_exps.weight"].tensor_type).astype(np.float32)
    dw=gguf.dequantize(tmap["blk.10.ffn_down_exps.weight"].data[e],tmap["blk.10.ffn_down_exps.weight"].tensor_type).astype(np.float32)
    assert gu.shape==(1024,2048) and dw.shape==(2048,512)
    return (gu[:512].copy(),gu[512:].copy(),dw.T.copy())
def run(w,x):
    g,u,d=w
    a=x@g.T
    return ((a/(1+np.exp(-np.clip(a,-80,80))))*(x@u.T))@d
def gauge(w):
    g,u,d=w
    s=np.sqrt(np.maximum(np.linalg.norm(d,axis=1),1e-20)/np.maximum(np.linalg.norm(u,axis=1),1e-20))
    return g.copy(),u*s[:,None],d/s[:,None]
def unit(w):
    return w/np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-20)
def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
def energy(a,b):
    return float(sum(np.square(x-y,dtype=np.float64).sum() for x,y in zip(a,b))/sum(np.square(y,dtype=np.float64).sum() for y in b))
def permute(w,perm,sign):
    return w[0][perm],w[1][perm]*sign[:,None],w[2][perm]*sign[:,None]
def greedy(s):
    # deterministic one-to-one assignment, heuristic not optimal Hungarian
    ii=np.argsort(s.ravel(),kind="stable")[::-1]; perm=np.full(s.shape[0],-1,dtype=int); used=np.zeros(s.shape[1],dtype=bool)
    for k in ii:
        a,b=divmod(int(k),s.shape[1])
        if perm[a]<0 and not used[b]:
            perm[a]=b; used[b]=True
            if used.all(): break
    assert np.unique(perm).size==len(perm)
    return perm
w0=gauge(load(anchor)); norm0=[unit(t) for t in w0]
features=rng.choice(2048,256,replace=False)
other=np.setdiff1d(np.arange(2048),features)
rows=[]
for e in selected[1:]:
    wraw=load(e); w=gauge(wraw); un=[unit(t) for t in w]
    # Match on 256/2048 coordinates only; sign flip of up & down is exact gauge.
    dots=[a[:,features]@b[:,features].T for a,b in zip(norm0,un)]
    score=dots[0]+np.abs(dots[1]+dots[2])
    ix=greedy(score)
    s=np.where((dots[1]+dots[2])[np.arange(512),ix]>=0,1,-1).astype(np.float32)
    wa=permute(w,ix,s)
    # Compare anchor approximation and shared pair average in the same gauge.
    before=run(wraw,x); after=run(wa,x)
    rawmean=tuple((a+b)*.5 for a,b in zip(w0,w))
    alignedmean=tuple((a+b)*.5 for a,b in zip(w0,wa))
    unaligned_error=energy(rawmean,w)
    aligned_error=energy(alignedmean,wa)
    heldcos=[]
    for a,b in zip(w0,wa):
        aa=unit(a[:,other]);bb=unit(b[:,other]);heldcos.append((aa*bb).sum(axis=1))
    row={"expert":e,"coactivation_count_train":int(peers[e]),"gauge_permutation_rel_output_error_fp32":rel(after,before),"heldout_coordinate_mean_cos_gate_up_down":[float(v.mean()) for v in heldcos],"heldout_coordinate_fraction_all_cos_gt_0p9":float(np.all(np.stack(heldcos)>.9,axis=0).mean()),"pair_mean_weight_nmse_unaligned":unaligned_error,"pair_mean_weight_nmse_aligned":aligned_error,"pair_mean_function_rel_error_unaligned":rel(run(rawmean,x),run(w,x)),"pair_mean_function_rel_error_aligned":rel(run(alignedmean,x),after),"anchor_function_rel_error":rel(run(w0,x),after)}
    print(json.dumps(row),flush=True);rows.append(row)
out={"scope":"Q3D6 actual packed layer10, four coactive experts chosen from historical surrogate router capture; math function on 90 historical hidden rows not current Q3D6 routes or BF16 truth. Mean replacement is lossy diagnostic, not trained candidate. Coordinate-heldout matching is a geometry control, not heldout language quality. Exact gauge in real arithmetic, FP32 tolerance only. No quantized repacking attempted.","capture_sha256":hashlib.sha256(capture.read_bytes()).hexdigest(),"model":model.name,"anchor":anchor,"experts":selected,"route_mass":route,"alignment":rows}
pathlib.Path(__file__).with_name("align_expert_pilot.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
for q in route: print(json.dumps(q))
