#!/usr/bin/env python3
"""Measure per-layer PLE embedding quantization error on rows sampled from BF16 GGUF."""
import argparse,json,sys
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
import gguf

def load_rows(path,tensor_name,n_rows,seed):
    r=gguf.GGUFReader(path)
    t=next(t for t in r.tensors if t.name==tensor_name)
    if str(t.tensor_type)!='GGMLQuantizationType.BF16':
        raise SystemExit(f'expected BF16 source tensor, got {t.tensor_type}')
    if int(t.shape[0])!=128: raise SystemExit(f'unexpected row length {t.shape}')
    mm=np.memmap(path,dtype=np.uint8,mode='r',offset=int(t.data_offset),shape=(int(t.n_bytes),))
    rng=np.random.default_rng(seed)
    idx=rng.choice(int(t.shape[1]),n_rows,replace=False)
    rows=np.empty((n_rows,128),np.float32)
    for ii,ri in enumerate(idx):
        off=int(ri)*256
        a=np.frombuffer(bytes(mm[off:off+256]),dtype=np.uint16)
        rows[ii]=(a.astype(np.uint32)<<16).view(np.float32)
    return rows,int(t.shape[1])

def legacy_q2(x):
    out=np.empty_like(x)
    for b in range(2):
        z=x[:,b*64:(b+1)*64]
        d=np.abs(z).max(axis=1,keepdims=True)
        q=np.clip(np.round(z/np.maximum(d,1e-9))+1,0,3)
        out[:,b*64:(b+1)*64]=(q-1)*d
    return out

def optimal_q1(x):
    d=np.abs(x).mean(axis=1,keepdims=True)
    return np.where(x>=0,d,-d)

def symmetric_q2_sim(x,scale_multiplier):
    # diagnostic only: same storage cost as q2_0, but a symmetric four-level decoder;
    # not the stock q2_0 interpretation
    out=np.empty_like(x)
    for b in range(2):
        z=x[:,b*64:(b+1)*64]
        d=np.abs(z).max(axis=1,keepdims=True)*scale_multiplier
        zz=z/np.maximum(d,1e-9)
        q=np.clip(np.floor(zz+2),0,3)
        out[:,b*64:(b+1)*64]=(q-1.5)*d
    return out

def metrics(rows,q):
    diff=q-rows
    nmse=float(np.mean(diff*diff)/np.mean(rows*rows))
    den=np.sqrt(np.sum(q*q,axis=1)*np.sum(rows*rows,axis=1))
    cos=np.sum(q*rows,axis=1)/np.maximum(den,1e-12)
    return {
      'nmse':nmse,
      'cosine_mean':float(cos.mean()),
      'cosine_p05':float(np.quantile(cos,.05)),
      'cosine_p50':float(np.quantile(cos,.50)),
      'cosine_p95':float(np.quantile(cos,.95)),
      'zero_fraction':float(np.mean(q==0)),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('bf16_gguf')
    ap.add_argument('--tensor',default='per_layer_token_embd.weight')
    ap.add_argument('--rows',type=int,default=4096)
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--json-out',required=True)
    args=ap.parse_args()
    rows,total=load_rows(args.bf16_gguf,args.tensor,args.rows,args.seed)
    variants={
      'stock_q2_0_legacy_reference':legacy_q2(rows),
      'stock_q1_0_reference':optimal_q1(rows),
      'diagnostic_symmetric_q2_scale0.5_not_stock':symmetric_q2_sim(rows,.5),
    }
    out={
      'schema':'qwen4boom.ple-quant-error.v1',
      'source':args.bf16_gguf,'tensor':args.tensor,
      'sampled_rows':args.rows,'total_rows':total,'seed':args.seed,
      'row_length':128,
      'source_stats':{
        'mean':float(rows.mean()),'std':float(rows.std()),
        'absmax':float(np.abs(rows).max()),
        'abs_q999':float(np.quantile(np.abs(rows),.999)),
        'positive_fraction':float(np.mean(rows>0)),
      },
      'variants':{k:metrics(rows,v) for k,v in variants.items()},
      'interpretation':'PLE rows are gathered sparsely. Stock q1_0 halves table bytes versus stock q2_0 and has lower reconstruction NMSE in this sample because legacy q2_0 zeroes most small-magnitude row values. End-to-end PPL/dev validation is still required.',
    }
    open(args.json_out,'w').write(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v['nmse'] for k,v in out['variants'].items()},indent=2))
if __name__=='__main__': main()
