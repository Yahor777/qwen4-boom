#!/usr/bin/env python3
"""Small continuation: weight similarity and shared-basis+residual correction."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0,'experiments/parallel')
import agent4_cross_expert as base
ROOT=Path(__file__).resolve().parents[2]
CORE=base.CORE;DUMP=base.DUMP

def load_ids(basepath):return base.load_ids(basepath)

def weight_similarity(gate,up,down,idsnp):
    counts=np.bincount(idsnp.reshape(-1),minlength=256);order=np.argsort(counts)[::-1]
    sel=np.concatenate([order[:16],order[64:96:4],rng_choice(order)]).astype(int)[:32]
    mats=[]
    for e in sel:
        mats.append(torch.cat([gate[e].reshape(-1),up[e].reshape(-1),down[e].reshape(-1)]).float())
    w=torch.stack(mats,0);norm=w.norm(dim=1,keepdim=True)+1e-20;cos=(w@w.T)/(norm@norm.T)
    wc=w-w.mean(dim=1,keepdim=True);cnorm=wc.norm(dim=1,keepdim=True)+1e-20;corr=(wc@wc.T)/(cnorm@cnorm.T)
    vals=[];cvals=[]
    for i in range(len(sel)):
        for j in range(i+1,len(sel)):
            vals.append(float(cos[i,j]));cvals.append(float(corr[i,j]))
    return {'selected_experts':list(map(int,sel)),'flattened_weight_cosine':{'mean':float(np.mean(vals)),'p05':float(np.quantile(vals,.05)),'median':float(np.median(vals)),'p95':float(np.quantile(vals,.95)),'max':float(np.max(vals))},'flattened_weight_pearson':{'mean':float(np.mean(cvals)),'p05':float(np.quantile(cvals,.05)),'median':float(np.median(cvals)),'p95':float(np.quantile(cvals,.95)),'max':float(np.max(cvals))},'selection':'top16 frequency, 8 mid-frequency, 8 lowest-frequency experts in the analyzed sample; some lowest-frequency experts may be unused'}

def rng_choice(order):
    nz=order[np.array([int(x) for x in order])>=0]
    # deterministic low end among experts with nonzero count where possible
    counts_order=np.array(order,dtype=int)
    return counts_order[-8:]

def main():
    torch.set_grad_enabled(False);dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    res={'note':'small continuation screen; same reference and split as cross_expert_redundancy','layers':[]}
    for layer in [0,39]:
        pre=f'blk.{layer}.';print('layer',layer,flush=True)
        def load_t(name):
            t=tm[pre+name];arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
            return torch.tensor(arr,device=dev)
        gate=load_t('ffn_gate_exps.weight');up=load_t('ffn_up_exps.weight');down=load_t('ffn_down_exps.weight')
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        x=torch.tensor(np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048))[:1024],device=dev)
        idsnp=load_ids(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids')[:1024];ids=torch.tensor(idsnp,device=dev,dtype=torch.long)
        z=x@router.T;z=z-z.max(dim=1,keepdim=True).values;sm=torch.exp(z);sm=sm/sm.sum(dim=1,keepdim=True)
        probs=torch.gather(sm,1,ids);probs=probs/probs.sum(dim=1,keepdim=True)
        yref=base.eval_joint(x,ids,probs,gate,up,down)
        cin=(torch.einsum('epd,epc->dc',gate,gate)+torch.einsum('epd,epc->dc',up,up))/256.0
        cout=torch.einsum('eop,eqp->oq',down,down)/256.0
        _,vinfull=torch.linalg.eigh(cin);_,voutfull=torch.linalg.eigh(cout)
        ws=weight_similarity(gate,up,down,idsnp)
        r=64;vin=vinfull[:,-r:].contiguous();vout=voutfull[:,-r:].contiguous()
        gh,uh,dh=base.shared_reconstruct(gate,up,down,vin,vout)
        qres=8
        # In-place residual correction, one tensor at a time, to stay within T4 memory.
        rg=gate-gh;del gate
        gh.add_(base.lowrank_approx(rg,qres));del rg
        ru=up-uh;del up
        uh.add_(base.lowrank_approx(ru,qres));del ru
        rd=down-dh;del down
        dh.add_(base.lowrank_approx(rd,qres));del rd
        gl,ul,dl=gh,uh,dh
        pred=base.eval_joint(x,ids,probs,gl,ul,dl)
        err=base.relerr_rows(pred[512:],yref[512:])
        shared_total=256*(1536*r*2)+(4096*r*2)+256*64
        resbytes=256*base.lowrank_bytes_per_expert(qres);total=shared_total+resbytes
        # q26 independent baseline is already measured in cross_expert_redundancy.json.
        erri=None;indbytes=None
        layerbytes=tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes
        res['layers'].append({'layer':layer,'weight_similarity':ws,'shared64_plus_independent_residual8':{'joint_rel_err_heldout':err,'physical_bytes_selected_layer_group':int(total),'bytes_per_expert':int(total//256),'storage_ratio_vs_current':float(total/layerbytes)}})
        del router,x,ids,probs,yref,gh,uh,dh,gl,ul,dl,pred
        torch.cuda.empty_cache()
    p=ROOT/'results/parallel/agent4/residual_weight_similarity.json';p.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'out':str(p)}))
if __name__=='__main__':main()
