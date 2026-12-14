#!/usr/bin/env python3
"""Bounded K3Pack-inspired codec pilot on real Qwen4 expert weights/activations.

Compares expert-local function error for existing quantized GGUF experts and
synthetic K3-style Q3 representations. This is a diagnostic pilot, not a
downstream quality claim.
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
    return (np.asarray(raw).view(np.uint16).astype(np.uint32)<<16).view(np.float32)

def deq_tensor(t,raw):
    if t.tensor_type.name=='BF16': return np.asarray(bf16_arr(raw),dtype=np.float32)
    return np.asarray(dequantize(raw,t.tensor_type),dtype=np.float32)

def tensors_by_name(path):
    r=GGUFReader(path)
    return {t.name:t for t in r.tensors}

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
            arr[row]=np.frombuffer(raw[base:base+ne0*nb0],dtype=np.uint8).view(np.int32)[:ne0]
        ids.append(arr)
    ids=np.concatenate(ids,axis=0)
    n=min(len(x),len(ids))
    return torch.tensor(x[:n]),torch.tensor(ids[:n],dtype=torch.long)

def load_bf16_expert(ts,layer,e):
    out=[]
    for kind in ['gate','up','down']:
        t=ts[f'blk.{layer}.ffn_{kind}_exps.weight']
        out.append(torch.tensor(deq_tensor(t,np.asarray(t.data[e])),dtype=torch.float32))
    return tuple(out)

def load_fused_expert(ts,layer,e):
    t=ts[f'blk.{layer}.ffn_gate_up_exps.weight']
    gu=torch.tensor(deq_tensor(t,np.asarray(t.data[e])),dtype=torch.float32)
    td=ts[f'blk.{layer}.ffn_down_exps.weight']
    d=torch.tensor(deq_tensor(td,np.asarray(td.data[e])),dtype=torch.float32)
    return gu[:INTER],gu[INTER:],d

def load_separate_expert(ts,layer,e):
    return tuple(torch.tensor(deq_tensor(ts[f'blk.{layer}.ffn_{kind}_exps.weight'],np.asarray(ts[f'blk.{layer}.ffn_{kind}_exps.weight'].data[e])),dtype=torch.float32) for kind in ['gate','up','down'])

def expert_fn(x,g,u,d):
    return (torch.nn.functional.silu(x@g.T)*(x@u.T))@d.T

def rel_err(a,b):
    return float(((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)).mean())

def cosine_rows(a,b):
    return float(torch.nn.functional.cosine_similarity(a,b,dim=1).mean())

def q3_matrix_storage(rows,cols,group):
    return 2+3*((rows*cols+7)//8)+rows*((cols+group-1)//group)

def expert_storage(width=512,dim=2048,group=128):
    return 2*q3_matrix_storage(width,dim,group)+q3_matrix_storage(dim,width,group)

def lloyd_1d(values,k,iters=16,init=None,lo=None,hi=None):
    v=values.detach().float().flatten().cpu()
    if len(v)>300000: v=v[torch.linspace(0,len(v)-1,300000).long()]
    v=torch.sort(v).values
    centers=torch.tensor(init,dtype=torch.float32) if init is not None else torch.quantile(v,torch.linspace(0,1,k+2)[1:-1])
    centers=torch.sort(centers).values.clone()
    for _ in range(iters):
        mids=(centers[:-1]+centers[1:])*.5
        idx=torch.bucketize(v,mids)
        sums=torch.zeros(k);sums.scatter_add_(0,idx,v)
        counts=torch.bincount(idx,minlength=k).float()
        nxt=torch.where(counts>0,sums/counts.clamp_min(1),centers)
        if float((nxt-centers).abs().max())<1e-5: centers=nxt;break
        centers=nxt
    if lo is not None: centers=centers.clamp_min(lo)
    if hi is not None: centers=centers.clamp_max(hi)
    return torch.sort(centers).values

def normal8():
    return torch.tensor([-1.0,-0.578276,-0.318598,-0.102541,0.102541,0.318598,0.578276,1.0])

def collect_norm_scales(mats,group,max_values=100000,seed=0):
    z=[];lg=[]
    gen=torch.Generator().manual_seed(seed)
    for w in mats:
        rows,cols=w.shape;pad=(-cols)%group;x=w.float()
        if pad:x=torch.nn.functional.pad(x,(0,pad))
        xg=x.reshape(rows,-1,group);sc=xg.abs().amax(-1,keepdim=True).clamp_min(2.0**-120)
        zz=(xg/sc).reshape(-1);ss=torch.log2(sc.reshape(-1))
        if len(zz)>max_values:
            ii=torch.randperm(len(zz),generator=gen)[:max_values];zz=zz[ii]
        if len(ss)>max_values//8:
            jj=torch.randperm(len(ss),generator=gen)[:max_values//8];ss=ss[jj]
        z.append(zz);lg.append(ss)
    return torch.cat(z),torch.cat(lg)

def learn_tables(sample_students,group):
    cbs=[];tabs=[]
    init=normal8().tolist()
    for mi in range(3):
        z,lg=collect_norm_scales([st[mi] for st in sample_students],group,seed=181+mi)
        cb=lloyd_1d(z.clamp(-1,1),8,iters=20,init=init,lo=-1,hi=1)
        cb[0]=-1;cb[-1]=1;cb=torch.sort(cb).values
        qlo=float(torch.quantile(lg,.0005));qhi=float(torch.quantile(lg,.9995));lg=lg.clamp(qlo,qhi)
        tab_log=lloyd_1d(lg,256,iters=8)
        tabs.append(torch.pow(torch.tensor(2.0),tab_log).half().float())
        cbs.append(cb.half().float())
    return cbs,tabs


def weighted_lloyd_1d(values,weights,k,iters=16,init=None,lo=None,hi=None):
    v=values.detach().float().flatten().cpu();ww=weights.detach().float().flatten().cpu()
    if len(v)>300000:
        keep=torch.linspace(0,len(v)-1,300000).long();v=v[keep];ww=ww[keep]
    order=torch.argsort(v);v=v[order];ww=ww[order]
    centers=torch.tensor(init,dtype=torch.float32) if init is not None else torch.quantile(v,torch.linspace(0,1,k+2)[1:-1])
    centers=torch.sort(centers).values.clone()
    for _ in range(iters):
        mids=(centers[:-1]+centers[1:])*.5
        idx=torch.bucketize(v,mids)
        sw=torch.zeros(k);sw.scatter_add_(0,idx,v*ww)
        cw=torch.zeros(k);cw.scatter_add_(0,idx,ww)
        nxt=torch.where(cw>0,sw/cw.clamp_min(1e-20),centers)
        if float((nxt-centers).abs().max())<1e-5:centers=nxt;break
        centers=nxt
    if lo is not None:centers=centers.clamp_min(lo)
    if hi is not None:centers=centers.clamp_max(hi)
    return torch.sort(centers).values

def collect_norm_scales_weighted(mats,group,colimp,max_values=100000,seed=0):
    z=[];lg=[];wt=[]
    gen=torch.Generator().manual_seed(seed)
    for w in mats:
        rows,cols=w.shape;pad=(-cols)%group;x=w.float()
        if pad:x=torch.nn.functional.pad(x,(0,pad))
        xg=x.reshape(rows,-1,group);sc=xg.abs().amax(-1,keepdim=True).clamp_min(2.0**-120)
        zz=(xg/sc).reshape(-1);ss=torch.log2(sc.reshape(-1))
        flat_cols=x.shape[1]
        ci=colimp.float().cpu()
        if len(zz)>max_values:
            ii=torch.randperm(len(zz),generator=gen)[:max_values]
        else:ii=torch.arange(len(zz))
        colidx=(ii%flat_cols)%cols
        z.append(zz[ii]);wt.append(ci[colidx])
        if len(ss)>max_values//8:
            jj=torch.randperm(len(ss),generator=gen)[:max_values//8];ss=ss[jj]
        lg.append(ss)
    return torch.cat(z),torch.cat(lg),torch.cat(wt)

def learn_activation_tables(sample_students,group,colimps):
    cbs=[];tabs=[];init=normal8().tolist()
    for mi in range(3):
        z,lg,wt=collect_norm_scales_weighted([st[mi] for st in sample_students],group,colimps[mi],seed=281+mi)
        cb=weighted_lloyd_1d(z.clamp(-1,1),wt,8,iters=20,init=init,lo=-1,hi=1)
        cb[0]=-1;cb[-1]=1;cb=torch.sort(cb).values
        qlo=float(torch.quantile(lg,.0005));qhi=float(torch.quantile(lg,.9995));lg=lg.clamp(qlo,qhi)
        tab_log=lloyd_1d(lg,256,iters=8)
        cbs.append(cb.half().float());tabs.append(torch.pow(torch.tensor(2.0),tab_log).half().float())
    return cbs,tabs

def scale_table_encode(raw,table):
    lt=torch.log2(table.clamp_min(2.0**-120));mids=(lt[:-1]+lt[1:])*.5
    idx=torch.bucketize(torch.log2(raw.float().clamp_min(2.0**-120)).contiguous(),mids)
    return table[idx],idx

def k3_quant_matrix(w,group,codebook,scale_table,alpha=1.0,bias=0.0,return_codes=False):
    rows,cols=w.shape;pad=(-cols)%group;x=w.float()
    if pad:x=torch.nn.functional.pad(x,(0,pad))
    xg=x.reshape(rows,-1,group)
    raw=xg.abs().amax(-1,keepdim=True).clamp_min(1e-12)*alpha
    scale,sc=scale_table_encode(raw,scale_table)
    xn=xg/scale
    cb=codebook.float();mids=(cb[:-1]+cb[1:])*.5+bias
    idx=torch.bucketize(xn.contiguous(),mids)
    y=(cb[idx]*scale).reshape(rows,-1)[:,:cols]
    if return_codes:
        return y.contiguous(),idx.reshape(rows,-1)[:,:cols].contiguous(),sc.reshape(rows,-1).contiguous()
    return y.contiguous()

def k3_quant_student(st,group,cbs,tabs):
    return tuple(k3_quant_matrix(w,group,cbs[i],tabs[i]) for i,w in enumerate(st))

def weighted_rel(a,b,w):
    er=(a-b).norm(dim=1)/(b.norm(dim=1).clamp_min(1e-20))
    return float((er*w).sum()/w.sum().clamp_min(1e-20))


def quant_student_recipe(st,group,cbs,tabs,alphas,biases):
    return tuple(k3_quant_matrix(w,group,cbs[i],tabs[i],alpha=alphas[i],bias=biases[i]) for i,w in enumerate(st))

def score_fn(xe,ref,st):
    y=expert_fn(xe,*st)
    return float((((y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20))**2).mean())

def calibrate_alpha_bias(bf,group,cbs,tabs,xcal,refcal):
    # Coordinate grid calibration, deliberately small and explicit. Alpha is quantized
    # approximately as in K3Pack (1/128 steps), bias as int8 units of 1/512.
    alphas=[1.0,1.0,1.0];biases=[0.0,0.0,0.0]
    alpha_grid=[64/128,80/128,96/128,104/128,112/128,120/128]
    bias_grid=[-4/512,-2/512,-1/512,0.0,1/512,2/512,4/512]
    for mi in range(3):
        best=None
        for a in alpha_grid:
            aa=list(alphas);aa[mi]=a
            q=quant_student_recipe(bf,group,cbs,tabs,aa,biases)
            m=score_fn(xcal,refcal,q)
            if best is None or m<best[0]:best=(m,a,biases[mi])
        alphas[mi]=best[1]
        bestb=None
        for b in bias_grid:
            bb=list(biases);bb[mi]=b
            q=quant_student_recipe(bf,group,cbs,tabs,alphas,bb)
            m=score_fn(xcal,refcal,q)
            if bestb is None or m<bestb[0]:bestb=(m,b)
        biases[mi]=bestb[1]
    return alphas,biases

def main():
    torch.set_num_threads(4)
    ap=argparse.ArgumentParser();ap.add_argument('bf16_gguf');ap.add_argument('q3d6_gguf');ap.add_argument('karlex_gguf');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--max-experts',type=int,default=32);ap.add_argument('--out',required=True)
    args=ap.parse_args()
    x,ids=load_act(args.activation_dump,args.layer);n=len(x)
    print('loading metadata',flush=True)
    bt=tensors_by_name(args.bf16_gguf);qt=tensors_by_name(args.q3d6_gguf);kt=tensors_by_name(args.karlex_gguf)
    rt=bt[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.tensor(deq_tensor(rt,rt.data),dtype=torch.float32)
    probs=torch.softmax(x@router.T,dim=1);top=torch.gather(probs,1,ids);top=top/top.sum(1,keepdim=True).clamp_min(1e-30)
    freq=torch.bincount(ids.reshape(-1),minlength=256)
    experts=torch.argsort(freq,descending=True)[:args.max_experts].tolist()
    # Learn layer/projection tables from up to 16 frequent experts.
    print('loading table sample',flush=True)
    sample=[load_bf16_expert(bt,args.layer,e) for e in experts[:16]]
    learned={g:learn_tables(sample,g) for g in [128,16]}
    input_imp=(x*x).mean(0).clamp_min(1e-20);input_imp=input_imp/input_imp.mean()
    hidden_imp=torch.zeros(INTER);hidden_count=0
    for e,st in zip(experts[:16],sample):
        pos=(ids==e).any(1).nonzero().reshape(-1)
        if len(pos):
            xe=x[pos]
            h=torch.nn.functional.silu(xe@st[0].T)*(xe@st[1].T)
            hidden_imp+=(h*h).mean(0)*len(pos);hidden_count+=len(pos)
    hidden_imp=(hidden_imp/max(hidden_count,1)).clamp_min(1e-20);hidden_imp=hidden_imp/hidden_imp.mean()
    colimps=[input_imp,input_imp,hidden_imp]
    actlearned={g:learn_activation_tables(sample,g,colimps) for g in [128,16]}
    del sample
    variants=['bf16','q3d6_q3k','karlex_mixed','k3_normal8_g128','k3_lloyd_g128','k3_lloyd_g16_equalbyte','k3_lloyd_g128_calibrated','k3_lloyd_g16_calibrated','k3_actlloyd_g16','k3_actlloyd_g16_calibrated']
    sums={v:{'num':0.0,'den':0.0,'cos':[],'rows':0} for v in variants}
    per=[]
    for ii,e in enumerate(experts):
        pos=(ids==e).any(1).nonzero().reshape(-1)
        if len(pos)<2:continue
        cols=[];ww=torch.zeros(len(pos))
        for j,row in enumerate(pos.tolist()):
            col=int((ids[row]==e).nonzero()[0,0]);cols.append(col);ww[j]=top[row,col]
        # Alternate rows into calibration/evaluation to avoid using the same positions
        # for threshold selection and reported error. Uncalibrated controls are scored
        # on the same evaluation rows.
        eval_idx=torch.arange(len(pos))%2==0
        cal_idx=~eval_idx
        pos_eval=pos[eval_idx];pos_cal=pos[cal_idx]
        xe=x[pos_eval]
        ww=torch.zeros(len(pos_eval))
        for j,row in enumerate(pos_eval.tolist()):
            col=int((ids[row]==e).nonzero()[0,0]);ww[j]=top[row,col]
        print(f'expert {ii+1}/{len(experts)} id{e} rows{len(pos)} eval{len(pos_eval)}',flush=True)
        bf=load_bf16_expert(bt,args.layer,e)
        ref=expert_fn(xe,*bf)
        xcal=x[pos_cal];refcal=expert_fn(xcal,*bf)
        cand={
            'bf16':bf,
            'q3d6_q3k':load_fused_expert(qt,args.layer,e),
            'karlex_mixed':load_separate_expert(kt,args.layer,e),
        }
        k3tables={
            'k3_normal8_g128':(128,(tuple(normal8() for _ in range(3)),learned[128][1])),
            'k3_lloyd_g128':(128,learned[128]),
            'k3_lloyd_g16_equalbyte':(16,learned[16]),
            'k3_actlloyd_g16':(16,actlearned[16]),
        }
        for name,(group,tables) in k3tables.items():
            cand[name]=k3_quant_student(bf,group,tables[0],tables[1])
        recipe_meta={}
        for src,name in [('k3_lloyd_g128','k3_lloyd_g128_calibrated'),('k3_lloyd_g16_equalbyte','k3_lloyd_g16_calibrated'),('k3_actlloyd_g16','k3_actlloyd_g16_calibrated')]:
            group,tables=k3tables[src]
            aa,bb=calibrate_alpha_bias(bf,group,tables[0],tables[1],xcal,refcal)
            cand[name]=quant_student_recipe(bf,group,tables[0],tables[1],aa,bb)
            recipe_meta[name]={'alpha':aa,'bias':bb}
        row={'expert':e,'rows':len(pos),'eval_rows':len(pos_eval),'calibration_rows':len(pos_cal),'recipes':recipe_meta}
        for v in variants:
            y=expert_fn(xe,*cand[v]);er=(y-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)
            row[v]={'rel_mean':float(er.mean()),'rel_weighted':float((er*ww).sum()/ww.sum()),'cos_mean':cosine_rows(y,ref)}
            sums[v]['num']+=float((er*ww).sum());sums[v]['den']+=float(ww.sum());sums[v]['cos'].append(row[v]['cos_mean']);sums[v]['rows']+=len(pos_eval)
        per.append(row)
        del bf,cand,ref,refcal,xcal
    agg={v:{'weighted_rel_l2':sums[v]['num']/max(sums[v]['den'],1e-20),'mean_cosine':float(np.mean(sums[v]['cos'])) if sums[v]['cos'] else None,'assignments':sums[v]['rows']} for v in variants}
    bytes_accounting={
        'q3d6_actual_q3k_expert_bytes':901120+450560,
        'k3_g128_expert_bytes':expert_storage(group=128),
        'k3_g16_equalbyte_expert_bytes':expert_storage(group=16),
        'note':'excludes per-layer tables/indexes for K3; actual GGUF Q3_K bytes measured from q3d6 tensor payload'
    }
    out={'schema':'qwen4boom.k3pack-codec-pilot.v1','status':'EXPERT_LOCAL_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':args.layer,'activation_rows':n,'experts_evaluated':len(per),'max_experts_requested':args.max_experts,'bytes':bytes_accounting,'aggregate':agg,'per_expert':per}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(agg,indent=2))
if __name__=='__main__':main()
