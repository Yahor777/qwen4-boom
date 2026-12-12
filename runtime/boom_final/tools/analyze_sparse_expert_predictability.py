#!/usr/bin/env python3
"""Analyze oracle dynamic sparsity structure in captured qwen4exp expert activations."""
import argparse,hashlib,json,os,sys,time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from inspect_qcap import iter_qcap, sha256_file


def concat_tokens(path, kind):
    parts=[]
    for rec in iter_qcap(path):
        a=rec['array']
        if kind=='input':
            # [1,1,token,hidden]
            parts.append(a[0,0])
        elif kind=='swiglu':
            # [1,token,slot,channel]
            parts.append(a[0])
        elif kind=='ids':
            # [1,1,token,slot]
            parts.append(a[0,0])
    return np.concatenate(parts,axis=0)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--capture-dir',required=True)
    ap.add_argument('--gguf',required=True)
    ap.add_argument('--layer',type=int,default=10)
    ap.add_argument('--out',required=True)
    ap.add_argument('--skip-first-record',action='store_true',default=True)
    args=ap.parse_args()
    cd=args.capture_dir
    x=concat_tokens(os.path.join(cd,f'ffn_moe_in-{args.layer}.qcap'),'input')
    h=concat_tokens(os.path.join(cd,f'ffn_moe_swiglu-{args.layer}.qcap'),'swiglu')
    ids=concat_tokens(os.path.join(cd,f'ffn_moe_topk-{args.layer}.qcap'),'ids').astype(np.int32)
    # drop the first short warm-up/control record, present in current perplexity captures
    if len(x)>1024 and len(x)%512==2:
        x=x[2:];h=h[2:];ids=ids[2:]
    ntok=min(len(x),len(h),len(ids));x=x[:ntok];h=h[:ntok];ids=ids[:ntok]

    # Down-projection column energy converts hidden magnitude into approximate output contribution.
    sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf.gguf_reader import GGUFReader
    from gguf import dequantize
    st=time.time()
    r=GGUFReader(args.gguf)
    t=next(z for z in r.tensors if z.name==f'blk.{args.layer}.ffn_down_exps.weight')
    nexperts=int(t.shape[2]); width=int(t.shape[0])
    energies=np.zeros((nexperts,width),dtype=np.float32)
    for e in range(nexperts):
        d=dequantize(t.data[e],t.tensor_type)  # [out,input]
        energies[e]=np.square(d,dtype=np.float32).sum(axis=0)
    deq_s=time.time()-st

    score=np.square(h.astype(np.float32,copy=False))*energies[ids.astype(np.int64)]
    flat=score.reshape(-1,width)
    rows=flat.shape[0]
    out={'schema':'qwen4boom.sparse-expert-predictability.v1','status':'MEASURED_ORACLE_SPARSITY_STRUCTURE_NOT_OPERATOR_NOT_DOWNSTREAM_PROOF','layer':args.layer,'tokens':int(ntok),'slots':int(rows),'capture_dir':cd,'dequantize_seconds':deq_s,'qcap_sha256':{},'blocks':{},'temporal':{},'static':{}}
    for fn in [f'ffn_moe_in-{args.layer}.qcap',f'ffn_moe_swiglu-{args.layer}.qcap',f'ffn_moe_topk-{args.layer}.qcap']:
        p=os.path.join(cd,fn);out['qcap_sha256'][fn]=sha256_file(p)

    # oracle coverage by fixed-width top channels and by channel blocks
    for k in [16,32,64,128,192,256,384]:
        part=np.partition(flat,-k,axis=1)[:,-k]
        cov=(part*np.ones_like(part)).sum() # overwritten below; explicit loop-free ratio
        topmask=flat>=part[:,None]
        cov=float((flat*topmask).sum()/flat.sum())
        out['static' if False else 'blocks'].setdefault('oracle_channel_topk',{})[str(k)]={'mean_energy_coverage':cov}

    for bs in [8,16,32,64,128]:
        nb=width//bs
        be=flat.reshape(rows,nb,bs).sum(axis=2)
        total=be.sum(axis=1)
        order=np.argsort(-be,axis=1)
        sorted_be=np.take_along_axis(be,order,axis=1)
        cfrac=np.cumsum(sorted_be,axis=1)/total[:,None]
        need={p:float(np.mean(np.argmax(cfrac>=p,axis=1)+1)) for p in [0.5,0.8,0.9,0.95]}
        # same-position neighboring slots share input but usually different experts; temporal adjacent tokens differ too.
        out['blocks'][f'block{bs}']={'blocks_per_row':nb,'oracle_blocks_needed_mean_for_coverage':need,'oracle_bytes_ratio_if_dense_block_rows':{p:need[p]/nb for p in need}}

    # temporal/block overlap of oracle top64 channel masks in the same expert slot position.
    k=64
    part=np.partition(flat,-k,axis=1)[:,-k]
    masks=(flat>=part[:,None]).reshape(ntok,8,width)
    jac1=[];jac8=[];sameexp=[]
    for lag in [1,2,4,8,16,32]:
        vals=[]
        for t in range(lag,ntok):
            for s in range(8):
                a=masks[t,s];b=masks[t-lag,s]
                vals.append(float(np.logical_and(a,b).sum()/np.logical_or(a,b).sum()))
        out['temporal'][f'lag{lag}_same_slot_top64_jaccard_mean']=float(np.mean(vals))
    for t in range(1,ntok):
        for s in range(8):
            if ids[t,s]==ids[t-1,s]:
                a=masks[t,s];b=masks[t-1,s]
                sameexp.append(float(np.logical_and(a,b).sum()/np.logical_or(a,b).sum()))
    out['temporal']['lag1_same_slot_same_expert_fraction']=float(np.mean([ids[t,s]==ids[t-1,s] for t in range(1,ntok) for s in range(8)]))
    out['temporal']['lag1_same_slot_same_expert_top64_jaccard_mean']=float(np.mean(sameexp)) if sameexp else None

    # static aggregate baseline: mean energy-ranked global channels per expert, evaluated only on rows routed to that expert.
    static_cov=[]
    for e in np.unique(ids):
        rows_e=np.where(ids.reshape(-1)==e)[0]
        se=flat[rows_e]
        mean_score=se.mean(axis=0)
        top=np.argsort(-mean_score)[:128]
        static_cov.append(float(se[:,top].sum()/se.sum()))
    out['static']['per_expert_top128_energy_coverage_mean']=float(np.mean(static_cov))
    out['static']['per_expert_top128_energy_coverage_p10']=float(np.quantile(static_cov,0.1))
    out['static']['experts_seen']=int(len(np.unique(ids)))

    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    with open(args.out,'w') as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2)[:5000])
if __name__=='__main__':main()
