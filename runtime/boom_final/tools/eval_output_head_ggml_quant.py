#!/usr/bin/env python3
"""Evaluate implementation-accurate ggml K-quant output-head replacements on captured student states."""

import argparse
import hashlib
import json
import os
import sys
import time

import ctypes

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_output_head_tiered_qat import QlogStream, load_hidden_rows, load_output_weight, sha256_path


def evaluate_matrix(weight_orig, weight_student, qlog, hidden_np, targets, device, batch_size=256):
    wo = torch.from_numpy(weight_orig).to(device)
    ws = torch.from_numpy(weight_student).to(device)
    h_all = torch.from_numpy(hidden_np).to(device)
    n = hidden_np.shape[0]
    kls=[]; nlls=[]; top1=[]
    with torch.no_grad():
        for start in range(0,n,batch_size):
            end=min(n,start+batch_size)
            h=h_all[start:end].float()
            lt=h @ wo.T
            lp_t=lt-torch.logsumexp(lt,dim=-1,keepdim=True)
            pt=torch.exp(lp_t)
            ls=h @ ws.T
            lp_s=ls-torch.logsumexp(ls,dim=-1,keepdim=True)
            kls.append((pt*(lp_t-lp_s)).sum(1).cpu().numpy())
            tgt=torch.from_numpy(targets[start:end]).to(device)
            nlls.append(-lp_s.gather(1,tgt[:,None]).squeeze(1).cpu().numpy())
            top1.append((ls.argmax(1)==tgt).float().cpu().numpy())
    kls=np.concatenate(kls);nlls=np.concatenate(nlls);top1=np.concatenate(top1)
    return {
        'kld_mean':float(kls.mean()),'kld_se':float(kls.std(ddof=1)/np.sqrt(len(kls))),'kld_p50':float(np.quantile(kls,.5)),'kld_p90':float(np.quantile(kls,.9)),
        'target_nll_mean':float(nlls.mean()),'target_nll_se':float(nlls.std(ddof=1)/np.sqrt(len(nlls))),'target_ppl':float(np.exp(nlls.mean())),
        'top1_target_agreement':float(top1.mean())
    }


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--quant-dir',required=True)
    ap.add_argument('--train-qcap',required=True)
    ap.add_argument('--train-qlog',required=True)
    ap.add_argument('--val-qcap',required=True)
    ap.add_argument('--val-qlog',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--high-rows',type=int,default=4096)
    ap.add_argument('--tier-only',action='store_true')
    args=ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGMLQuantizationType
    libggml=ctypes.CDLL('/home/ubuntu/build-llama-qwen4-cpu/bin/libggml-cpu.so')

    def dequantize_fast(raw, typ):
        name={GGMLQuantizationType.Q2_K:'dequantize_row_q2_K',GGMLQuantizationType.Q3_K:'dequantize_row_q3_K',GGMLQuantizationType.Q4_K:'dequantize_row_q4_K'}[typ]
        fn=getattr(libggml,name);fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_float),ctypes.c_int64]
        out=np.empty(w0.size,dtype=np.float32)
        fn(raw.ctypes.data,out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),w0.size)
        return out.reshape(w0.shape)

    train_q=QlogStream(args.train_qlog);val_q=QlogStream(args.val_qlog)
    train_h=load_hidden_rows(args.train_qcap,train_q.n_rows);val_h=load_hidden_rows(args.val_qcap,val_q.n_rows)
    _,train_t=train_q.targets();_,val_t=val_q.targets()
    w0,meta=load_output_weight(args.model)
    counts=np.bincount(train_t,minlength=w0.shape[0])
    freq_high=np.argsort(-counts,kind='stable')[:args.high_rows]
    rng=np.random.default_rng(1234)
    rand_high=rng.choice(w0.shape[0],size=args.high_rows,replace=False)
    variants=[]
    quant_types=[('q3_K',GGMLQuantizationType.Q3_K)] if args.tier_only else [('q2_K',GGMLQuantizationType.Q2_K),('q3_K',GGMLQuantizationType.Q3_K),('q4_K',GGMLQuantizationType.Q4_K)]
    for name,typ in quant_types:
        path=os.path.join(args.quant_dir,name+'.raw')
        if not os.path.exists(path): continue
        raw=np.fromfile(path,dtype=np.uint8)
        wq=dequantize_fast(np.ascontiguousarray(raw),typ).astype(np.float32)
        if not args.tier_only:
            variants.append((name+'_uniform',wq,int(raw.nbytes),{'type_id':int(typ),'raw_sha256':hashlib.sha256(raw.data).hexdigest()}))
        if name=='q3_K':
            wt=wq.copy();wt[freq_high]=w0[freq_high]
            row_q5=meta['stored_bytes']//w0.shape[0]
            row_q3=int(raw.nbytes//w0.shape[0])
            bytes_t=len(freq_high)*row_q5+(w0.shape[0]-len(freq_high))*row_q3
            variants.append((name+'_freqtier'+str(args.high_rows),wt,int(bytes_t),{'high_rows':'train_target_frequency'}))
            wr=wq.copy();wr[rand_high]=w0[rand_high]
            if not args.tier_only:
                variants.append((name+'_randtier'+str(args.high_rows),wr,int(bytes_t),{'high_rows':'random_control'}))
        del wq
    result={'schema':'qwen4boom.output-head-ggml-quant-eval.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'BOUNDED_CAPTURED_STATE_SCREEN_NOT_RUNTIME_OR_BF16_PROOF','model':{'path':args.model,'sha256':sha256_path(args.model)},'baseline_output_bytes':int(meta['stored_bytes']),'data':{'train_rows':int(train_h.shape[0]),'validation_rows':int(val_h.shape[0]),'teacher':'exact dequantized production Q5_K output head applied to real captured production hidden states; qlog used for token targets/alignment only'},'variants':{}}
    base_train=evaluate_matrix(w0,w0,train_q,train_h,train_t,device)
    base_val=evaluate_matrix(w0,w0,val_q,val_h,val_t,device)
    result['exact_control']={'train':base_train,'validation':base_val,'note':'exact control is tautological for KLD because teacher and student use the same dequantized head; target PPL verifies capture alignment'}
    for name,wq,nbytes,minfo in variants:
        rel=float(np.sqrt(np.sum((wq-w0)**2))/np.sqrt(np.sum(w0**2)))
        rowcos=float(np.mean(np.sum(wq*w0,axis=1)/(np.linalg.norm(wq,axis=1)*np.linalg.norm(w0,axis=1)+1e-12)))
        ent={
            'bytes':nbytes,'compression_ratio_vs_q5':float(meta['stored_bytes']/nbytes),'weight_rel_l2':rel,'weight_row_cosine_mean':rowcos,
            'train':evaluate_matrix(w0,wq,train_q,train_h,train_t,device),
            'validation':evaluate_matrix(w0,wq,val_q,val_h,val_t,device),
        }
        ent.update(minfo)
        result['variants'][name]=ent
        print(name,json.dumps({'bytes':nbytes,'val_kld':ent['validation']['kld_mean'],'val_ppl':ent['validation']['target_ppl'],'relL2':rel}),flush=True)
        del wq
        if device.type=='cuda': torch.cuda.empty_cache()
    result['frequency']={'nonzero_train_target_rows':int(np.count_nonzero(counts)),'train_target_mass_in_high_rows':float(counts[freq_high].sum()/counts.sum()),'validation_target_mass_in_high_rows':float(np.isin(val_t,freq_high).mean())}
    with open(args.out,'w') as f: json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'out':args.out},indent=2))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
