#!/usr/bin/env python3
"""Pilot layerwise QA-refit diagnostic for low-bit routed experts.

Measures exact teacher mixture error of quantized experts on captured activations,
then fits replacement down matrices against the teacher residual on a fit split.
This is diagnostic research evidence, not a deployable quality claim.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize

HID=2048; INTER=512

def bf16_arr(raw):
    u=np.asarray(raw).view(np.uint16).astype(np.uint32)<<16
    return u.view(np.float32)

def load_act(dump,layer):
    dump=Path(dump)
    x=np.memmap(dump/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,HID).copy()
    chunks=sorted(dump.glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]))
    ids=[]
    for cp in chunks:
        ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','))
        raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8)
        arr=np.empty((ne1,ne0),dtype=np.int32)
        for row in range(ne1):
            base=row*nb1
            for j in range(ne0): arr[row,j]=np.frombuffer(raw[base+j*nb0:base+j*nb0+4],dtype=np.int32)[0]
        ids.append(arr)
    ids=np.concatenate(ids,axis=0)
    n=min(len(x),len(ids))
    return torch.tensor(x[:n]),torch.tensor(ids[:n],dtype=torch.long)

def tensors_by_name(path):
    r=GGUFReader(path)
    return {t.name:t for t in r.tensors}

def deq_tensor(t,raw):
    if t.tensor_type.name=='BF16':
        arr=bf16_arr(raw)
    else:
        arr=dequantize(raw,t.tensor_type)
    return np.asarray(arr)

def load_expert_fp(ts,layer,e,prefix):
    if f'blk.{layer}.ffn_gate_up_exps.weight' in ts:
        t=ts[f'blk.{layer}.ffn_gate_up_exps.weight']
        gu=torch.tensor(deq_tensor(t,np.asarray(t.data[e])),dtype=torch.float32)
        td=ts[f'blk.{layer}.ffn_down_exps.weight']
        d=torch.tensor(deq_tensor(td,np.asarray(td.data[e])),dtype=torch.float32)
        return gu[:INTER],gu[INTER:],d
    out=[]
    for kind in ['gate','up','down']:
        t=ts[f'blk.{layer}.ffn_{kind}_exps.weight']
        arr=deq_tensor(t,np.asarray(t.data[e]))
        out.append(torch.tensor(arr,dtype=torch.float32))
    return out

def expert_h(x,g,u):return torch.nn.functional.silu(x@g.T)*(x@u.T)

def mixture(x,ids,weights,experts,downs=None):
    out=torch.zeros(len(x),HID)
    for e in weights:
        mask=(ids==e).any(dim=1)
        pos=mask.nonzero().reshape(-1)
        if len(pos)==0:continue
        p=weights[e][pos]
        g,u,d=experts[e]
        dd=downs[e] if downs is not None else d
        out.index_add_(0,pos,(expert_h(x[pos],g,u)@dd.T)*p.unsqueeze(1))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('teacher_gguf');ap.add_argument('quant_gguf');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--lam',type=float,default=30.0);ap.add_argument('--lam-grid',default='');ap.add_argument('--out',required=True);ap.add_argument('--max-rows',type=int,default=0);ap.add_argument('--max-experts',type=int,default=0)
    args=ap.parse_args()
    x,ids=load_act(args.activation_dump,args.layer)
    if args.max_rows:
        x=x[:args.max_rows];ids=ids[:args.max_rows]
    n=len(x); nfit=max(1,int(n*0.75))
    perm=torch.randperm(n,generator=torch.Generator().manual_seed(20261212))
    fit=perm[:nfit];test=perm[nfit:]
    print('loading teacher',flush=True);tt=tensors_by_name(args.teacher_gguf)
    print('loading quant',flush=True);qt=tensors_by_name(args.quant_gguf)
    rt=tt[f'blk.{args.layer}.ffn_gate_inp.weight']
    router=torch.tensor(bf16_arr(rt.data) if rt.tensor_type.name=='BF16' else dequantize(rt.data,rt.tensor_type),dtype=torch.float32)
    logits=x@router.T
    probs=torch.softmax(logits,dim=1)
    top=torch.gather(probs,1,ids)
    top=top/top.sum(dim=1,keepdim=True).clamp_min(1e-30)
    used=sorted(set(ids.reshape(-1).tolist()))
    if args.max_experts:
        freq=torch.bincount(ids.reshape(-1),minlength=256)
        used=sorted((torch.argsort(freq,descending=True)[:args.max_experts]).tolist())
    print('used experts',len(used),flush=True)
    teacher={};quant={};weights={}
    for i,e in enumerate(used):
        if i%50==0:print('load expert',i,flush=True)
        teacher[e]=load_expert_fp(tt,args.layer,e,'teacher')
        quant[e]=load_expert_fp(qt,args.layer,e,'quant')
        mask=(ids==e).any(dim=1)
        pos=mask.nonzero().reshape(-1)
        # weight for this expert in each row: there is at most one hit per row
        w=torch.zeros(n)
        for row in pos.tolist():
            col=int((ids[row]==e).nonzero()[0,0]);w[row]=top[row,col]
        weights[e]=w
    print('building reference',flush=True)
    ref=mixture(x,ids,weights,teacher)
    base=mixture(x,ids,weights,quant)
    def rel(a,b):return ((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20))
    res={'layer':args.layer,'rows':n,'used_experts':len(used),'baseline_quant':{'fit_mean':float(rel(base[fit],ref[fit]).mean()),'test_mean':float(rel(base[test],ref[test]).mean()),'all_mean':float(rel(base,ref).mean())}}
    # coordinate-descent down refit using quantized gate/up; fit rows only
    qslots={}
    xfit=x[fit];reffit=ref[fit]
    remap={int(p):i for i,p in enumerate(fit.tolist())}
    for e in used:
        pos=(ids[fit]==e).any(dim=1).nonzero().reshape(-1)
        if len(pos)==0:continue
        p=[]
        for lp in pos.tolist():
            row=int(fit[lp]);col=int((ids[row]==e).nonzero()[0,0]);p.append(float(top[row,col]))
        qslots[e]={'pos':pos,'p':torch.tensor(p)}
    d0={e:quant[e][2].clone() for e in qslots}
    lam_values=[float(z) for z in args.lam_grid.split(',') if z] or [args.lam]
    res['qa_refit_fp_down']={'lambda_results':{},'note':'refit down remains FP32 in this diagnostic; deployable packing/requantization is not yet proven'}
    # cache hidden activations once; refit is repeated only for the regularization sweep
    hcache={e:expert_h(xfit[sl['pos']],quant[e][0],quant[e][1])*sl['p'].unsqueeze(1) for e,sl in qslots.items()}
    for lam in lam_values:
        dcur={e:quant[e][2].clone() for e in qslots}
        M=torch.zeros(len(xfit),HID);contrib={}
        for e,sl in qslots.items():
            c=hcache[e]@dcur[e].T;contrib[e]=c;M.index_add_(0,sl['pos'],c)
        hist=[float(rel(M,reffit).mean())]
        for sweep in range(2):
            for e,sl in qslots.items():
                h=hcache[e]
                base_target=reffit[sl['pos']]-(M[sl['pos']]-contrib[e])
                gram=h.T@h
                scale=torch.diag(gram).mean().clamp_min(1e-12);reg=lam*scale+1e-10
                gram=gram+reg*torch.eye(INTER)
                rhs=h.T@base_target+reg*d0[e].T
                dn=torch.linalg.solve(gram,rhs).T
                cn=h@dn.T
                M.index_add_(0,sl['pos'],cn-contrib[e]);contrib[e]=cn;dcur[e]=dn
            hist.append(float(rel(M,reffit).mean()))
        dall={e:quant[e][2] for e in quant};dall.update(dcur)
        qa=mixture(x,ids,weights,quant,dall)
        res['qa_refit_fp_down']['lambda_results'][str(lam)]={'fit_mean':float(rel(qa[fit],ref[fit]).mean()),'test_mean':float(rel(qa[test],ref[test]).mean()),'all_mean':float(rel(qa,ref).mean()),'fit_history':hist}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps({'schema':'qwen4boom.iq-qa-refit-pilot.v1','status':'LAYERWISE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','params':{'lam':args.lam,'lam_grid':args.lam_grid},'results':res},indent=2)+'\n')
    print(json.dumps(res,indent=2))
if __name__=='__main__':main()
