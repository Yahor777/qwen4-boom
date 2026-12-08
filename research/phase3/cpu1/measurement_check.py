import sys,json,zlib,lzma,math,os
from pathlib import Path
REPO_ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO_ROOT/'src'))
from qwen4boom.hf_stream import HfStreamingCheckpoint,tensor_bytes_to_float32
import numpy as np
REV='e45bb9529f2e6c3f4c2c91984926a3e1619f296d'
CACHE_DIR=REPO_ROOT/'data'/'hf_cache_phase3'
ck=HfStreamingCheckpoint('Qwen/Qwen4-35B-A3B',revision=REV,cache_dir=CACHE_DIR)
ts=ck.tensors()

def comp_metrics(data):
    out={'raw_bytes':len(data)}
    for name,fun in [
        ('zlib9',lambda b:zlib.compress(b,9)),
        ('lzma6',lambda b:lzma.compress(b,preset=6)),
    ]:
        c=fun(data);out[name+'_bytes']=len(c);out[name+'_ratio']=len(data)/len(c)
    # byte-plane split for 2-byte scalar streams: all high bytes then all low bytes
    a=np.frombuffer(data,dtype=np.uint8)
    if len(a)%2==0:
        hi=a[1::2].tobytes();lo=a[0::2].tobytes()
        z=len(zlib.compress(hi,9))+len(zlib.compress(lo,9))
        x=len(lzma.compress(hi,preset=6))+len(lzma.compress(lo,preset=6))
        out['zlib9_split_byteplanes_bytes']=z;out['zlib9_split_byteplanes_ratio']=len(data)/z
        out['lzma6_split_byteplanes_bytes']=x;out['lzma6_split_byteplanes_ratio']=len(data)/x
    return out

def entropy_symbols(q):
    vals,cnt=np.unique(q,return_counts=True);p=cnt/cnt.sum()
    return float(-(p*np.log2(p)).sum())

def qmetrics(data,shape,bits_list=(1,2,3,4,8)):
    x=tensor_bytes_to_float32(data,'BF16').reshape(shape)
    res={}
    for bits in bits_list:
        qmax=2**bits-1
        mn=x.min(axis=-1,keepdims=True);mx=x.max(axis=-1,keepdims=True)
        scale=(mx-mn).clip(1e-12)/qmax
        q=np.rint((x-mn)/scale).clip(0,qmax).astype(np.uint8)
        rec=(q*scale+mn).astype(np.float32)
        err=float(np.linalg.norm(rec-x)/(np.linalg.norm(x)+1e-20))
        ent=entropy_symbols(q)
        uv,uc=np.unique(q,return_counts=True); modev=uv[np.argmax(uc)]
        n=x.size
        fixed_bits=bits+32/x.shape[-1] # BF16 min plus BF16 max per row, amortized over columns
        res[str(bits)]={'entropy_bits_per_weight':ent,'fixed_payload_plus_minmax_bits_per_weight':fixed_bits,'relative_frobenius_error':err,'most_common_fraction':float((q==modev).mean())}
    return res

out={'revision':REV,'samples':{},'joint_compression':{},'ple_structure':{},'cross_layer_dense':{},'sparse_thresholds':{}}
# Deterministic expert slices: 3 layers x 2 experts x 2 tensor types, fetched by HTTP range reads.
expert_datas=[]
for layer in [0,20,39]:
    for expert in [0,127]:
        for tensor in ['down_proj','gate_up_proj']:
            name=f'model.language_model.layers.{layer}.mlp.experts.{tensor}'
            data=ck.cached_first_dim(name,expert,1,namespace='phase3_experts')
            fn=f'layer{layer}_expert{expert}_{tensor}'
            expert_datas.append((fn,data))
            out['samples']['expert:'+fn]=comp_metrics(data)
            shape=(-1,512) if 'down_proj' in fn else (-1,2048)
            out['samples']['expert:'+fn]['quantization']=qmetrics(data,shape,(1,2,3,4))
# joint expert compression all slices
cat=b''.join(d for _,d in expert_datas)
ind_z=sum(len(zlib.compress(d,9)) for _,d in expert_datas); ind_x=sum(len(lzma.compress(d,preset=6)) for _,d in expert_datas)
out['joint_compression']['expert_slices']={'raw_bytes':len(cat),'sum_individual_zlib9':ind_z,'joint_zlib9':len(zlib.compress(cat,9)),'sum_individual_lzma6':ind_x,'joint_lzma6':len(lzma.compress(cat,preset=6))}
# PLE sample rows from deterministic shards/blocks
ple_names=[n for n in ts if 'ngram_embedding.shard_' in n]
sel_names=[ple_names[i] for i in [0,31,63,95,127]]
ple_blocks=[]
for j,n in enumerate(sel_names):
    start=(j*173)%1000
    data=ck.cached_first_dim(n,start,512,namespace='phase3_ple')
    key=f'ple_shard{j}_rows{start}'
    ple_blocks.append((key,data))
    out['samples'][key]=comp_metrics(data)
    out['samples'][key]['quantization']=qmetrics(data,(512,128),(1,2,4,8))
# joint PLE compression
catp=b''.join(d for _,d in ple_blocks)
ind_z=sum(len(zlib.compress(d,9)) for _,d in ple_blocks); ind_x=sum(len(lzma.compress(d,preset=6)) for _,d in ple_blocks)
out['joint_compression']['ple_blocks']={'raw_bytes':len(catp),'sum_individual_zlib9':ind_z,'joint_zlib9':len(zlib.compress(catp,9)),'sum_individual_lzma6':ind_x,'joint_lzma6':len(lzma.compress(catp,preset=6))}
# PLE structure: duplicates, cosine, covariance rank on sample
X=[]
for _,d in ple_blocks:X.append(tensor_bytes_to_float32(d,'BF16').reshape(512,128))
X=np.concatenate(X,0)
# row normalize
Xc=X-X.mean(0,keepdims=True)
norm=np.linalg.norm(Xc,axis=1,keepdims=True)+1e-20
xn=Xc/norm
cos=np.abs(xn@xn.T);np.fill_diagonal(cos,0)
exact_dup=int((np.all(X[:,None,:]==X[None,:,:],axis=2)).sum())-len(X)
cov=np.cov(Xc,rowvar=False)
ev=np.linalg.eigvalsh(cov)[::-1];energy=np.cumsum(ev)/ev.sum()
out['ple_structure']={
 'rows':int(X.shape[0]),'exact_duplicate_pairs':exact_dup,
 'max_abs_centered_cosine':float(cos.max()),'p99_abs_centered_cosine':float(np.quantile(cos,.99)),'mean_abs_centered_cosine':float(cos.mean()),
 'rank90_covariance_energy':int(np.searchsorted(energy,.9)+1),'rank95_covariance_energy':int(np.searchsorted(energy,.95)+1),'rank99_covariance_energy':int(np.searchsorted(energy,.99)+1),
 'row_norm_mean':float(np.linalg.norm(X,axis=1).mean()),'row_norm_cv':float(np.linalg.norm(X,axis=1).std()/np.linalg.norm(X,axis=1).mean())
}
# Dense linear attention same-row cross-layer correlation sample. Pick first 3 linear layers.
lin=[]
for layer in range(40):
    n=f'model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight'
    if n in ts:lin.append((layer,n))
sel=lin[:3]
rowblocks=[]
for layer,n in sel:
    data=ck.cached_first_dim(n,256,32,namespace='phase3_dense')
    rowblocks.append((layer,tensor_bytes_to_float32(data,'BF16').reshape(32,2048)))
# pair cosine same row and relative replacement error
pairs=[]
for i in range(len(rowblocks)):
 for j in range(i+1,len(rowblocks)):
  li,a=rowblocks[i];lj,b=rowblocks[j]
  cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-20)
  err=np.linalg.norm(a-b,axis=1)/(np.linalg.norm(a,axis=1)+1e-20)
  pairs.append({'layers':[li,lj],'mean_same_row_cosine':float(cos.mean()),'max_same_row_cosine':float(cos.max()),'mean_replacement_relerr':float(err.mean())})
out['cross_layer_dense']['in_proj_qkv_rows256_287']=pairs
# Token embedding/lm_head tying sample: matched rows share token index in both matrices.
start=4096;count=128
arrays=[]
for matrix_name in ['model.language_model.embed_tokens.weight','lm_head.weight']:
    data=ck.cached_first_dim(matrix_name,start,count,namespace='phase3_embedding')
    arrays.append(tensor_bytes_to_float32(data,'BF16').reshape(count,2048))
e,h=arrays
cos_rows=(e*h).sum(1)/(np.linalg.norm(e,axis=1)*np.linalg.norm(h,axis=1)+1e-20)
# Measure replacing the output head row h by the embedding row e, before and after optimal scalar rescaling.
rel=np.linalg.norm(h-e,axis=1)/(np.linalg.norm(h,axis=1)+1e-20)
scale=(e*h).sum(1)/(e*e).sum(1)
rel_scaled=np.linalg.norm(h-scale[:,None]*e,axis=1)/(np.linalg.norm(h,axis=1)+1e-20)
out['embedding_lm_head_tying']={'rows':count,'start_row':start,'mean_same_token_cosine':float(cos_rows.mean()),'p10_cosine':float(np.quantile(cos_rows,.1)),'p90_cosine':float(np.quantile(cos_rows,.9)),'mean_direct_replacement_relerr':float(rel.mean()),'mean_best_scalar_replacement_relerr':float(rel_scaled.mean())}
# Sparse coding storage thresholds exact arithmetic
# COO: BF16 value + uint32 index = 6 bytes per nonzero; dense BF16 = 2 bytes/weight. Break-even density 1/3 before pointers.
# For q-bit dense base payload plus sparse correction, report representative thresholds.
out['sparse_thresholds']={
 'coo_bf16_value_u32_index_max_density_vs_bf16_dense':2/6,
 'bitmap_index_bf16_value_bits_per_original_weight_formula':'1 + 16*density',
 'bitmap_index_int4_value_bits_per_original_weight_formula':'1 + 4*density',
 'bitmap_index_bf16_examples':{'density_1p0':1+16,'density_0p1':1+1.6,'density_0p01':1+0.16},
 'bitmap_index_int4_examples':{'density_1p0':1+4,'density_0p1':1+0.4,'density_0p01':1+0.04},
 'note':'bitmap formula is bits per original weight including bitmap plus value bits only at nonzero positions; pointers/scales/alignment excluded'
}
outpath=Path(__file__).with_name('measurements.json')
json.dump(out,open(outpath,'w'),indent=2)
print(json.dumps({'out':str(outpath),'samples':len(out['samples']),'ple':out['ple_structure'],'joint':out['joint_compression'],'cross':out['cross_layer_dense']},indent=2))
