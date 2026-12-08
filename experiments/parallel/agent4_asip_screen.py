#!/usr/bin/env python3
"""Activation-aware shared input projection (ASIP) Stage A screen for Agent 3 candidate."""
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
CONFIGS=[('P2',1016,255),('P3',677,170),('P4',384,192),('P6',256,128)]
BATCH=256

def load_ids(p):return base.load_ids(p)

def gather_active_y(y,ids):
    # y [E,n,O], ids [n,8] -> [n,8,O]
    n=ids.shape[0];tok=torch.arange(n,device=y.device).repeat_interleave(8)
    return y[ids.reshape(-1),tok].reshape(n,8,y.shape[-1])

def eval_factored(x,ids,probs,vin,ag,au,vd,ad,batch=BATCH):
    # vin [2048,rg], ag/au [E,512,rg], vd [512,rd], ad [E,2048,rd]
    routed=[];sloterrs=[];relden=[]
    for st in range(0,x.shape[0],batch):
        xb=x[st:st+batch];ib=ids[st:st+batch];pb=probs[st:st+batch]
        z=xb@vin
        g=torch.einsum('nr,epr->enp',z,ag)
        u=torch.einsum('nr,epr->enp',z,au)
        h=torch.nn.functional.silu(g)*u
        v=torch.einsum('enp,pr->enr',h,vd)
        y=torch.einsum('enr,eor->eno',v,ad)
        routed.append(base.joint_from_y(y,ib,pb))
        ya=gather_active_y(y,ib)
        sloterrs.append(ya)
        del g,u,h,v,y,ya
    return torch.cat(routed,0),torch.cat(sloterrs,0) if sloterrs else None

def active_reference(x,ids,probs,gate,up,down,batch=BATCH,need_h=False):
    routed=[];ys=[];hs=[]
    for st in range(0,x.shape[0],batch):
        xb=x[st:st+batch];ib=ids[st:st+batch];pb=probs[st:st+batch]
        gg=torch.einsum('nd,epd->enp',xb,gate)
        uu=torch.einsum('nd,epd->enp',xb,up)
        hh=torch.nn.functional.silu(gg)*uu
        yy=torch.einsum('enp,eop->eno',hh,down)
        routed.append(base.joint_from_y(yy,ib,pb))
        ys.append(gather_active_y(yy,ib))
        if need_h:hs.append(gather_active_y(hh,ib))
        del gg,uu,hh,yy
    return torch.cat(routed,0),torch.cat(ys,0),torch.cat(hs,0) if need_h else None

def coeffs(gate,up,down,vin,vd):
    ag=torch.einsum('epd,dr->epr',gate,vin)
    au=torch.einsum('epd,dr->epr',up,vin)
    # down logical [E,out=2048,in=512], project input dim p=512
    ad=torch.einsum('eop,pr->eor',down,vd)
    return ag,au,ad

def independent_svd_eval(x,ids,probs,gate,up,down,q,batch=BATCH):
    outs=[]
    gl=base.lowrank_approx(gate,q);ul=base.lowrank_approx(up,q);dl=base.lowrank_approx(down,q)
    ref=base.eval_joint(x,ids,probs,gl,ul,dl,batch)
    del gl,ul,dl
    return ref

def rand_basis_like(vin,vd,seed):
    g=torch.Generator(device='cpu').manual_seed(seed)
    a=torch.randn(vin.shape,generator=g);q,_=torch.linalg.qr(a);vinr=q[:,:vin.shape[1]].to(vin.device)
    a=torch.randn(vd.shape,generator=g);q,_=torch.linalg.qr(a);vdr=q[:,:vd.shape[1]].to(vd.device)
    return vinr,vdr

def summarize_err(pred,ref):
    per=((pred-ref).norm(dim=1)/(ref.norm(dim=1)+1e-20))
    return {'mean':float(per.mean()),'p50':float(per.quantile(.5)),'p95':float(per.quantile(.95)),'p99':float(per.quantile(.99)),'max':float(per.max())}

def active_err(pred_active,ref_active):
    # [E,n,8,O] flattened slots, but n alignment odd due concat dimension 1; calculate flattened matching vectors
    num=(pred_active-ref_active).norm(dim=-1);den=ref_active.norm(dim=-1)+1e-20;per=num/den
    return {'mean':float(per.mean()),'p50':float(per.quantile(.5)),'p95':float(per.quantile(.95)),'p99':float(per.quantile(.99)),'max':float(per.max())}

def main():
    torch.set_grad_enabled(False);dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    res={'seed':20261208,'scope':'ASIP Stage A projection-only screen; English WikiText activations only; reference dequantized mixed IQ2/IQ3 GGUF, not original BF16','split':'rows 0-1023 fit/calibration, rows 1024-2047 validation','configs':[{'name':n,'rg':rg,'rd':rd} for n,rg,rd in CONFIGS],'layers':[]}
    for layer in [0,10,39]:
        t0=time.time();pre=f'blk.{layer}.';print('layer',layer,flush=True)
        def load_t(name):
            t=tm[pre+name];arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
            return torch.tensor(arr,device=dev)
        gate=load_t('ffn_gate_exps.weight');up=load_t('ffn_up_exps.weight');down=load_t('ffn_down_exps.weight')
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        x=torch.tensor(np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048))[:2048],device=dev)
        idsnp=load_ids(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids')[:2048];ids=torch.tensor(idsnp,device=dev,dtype=torch.long)
        zr=x@router.T;zr=zr-zr.max(dim=1,keepdim=True).values;sm=torch.exp(zr);sm=sm/sm.sum(dim=1,keepdim=True)
        probs=torch.gather(sm,1,ids);probs=probs/probs.sum(dim=1,keepdim=True)
        print('reference',flush=True)
        yref,yact,hact=active_reference(x,ids,probs,gate,up,down,need_h=True)
        xcal=x[:1024];xval=x[1024:]
        cx=(xcal.T@xcal)/xcal.shape[0]
        evx,vxfull=torch.linalg.eigh(cx)
        # down covariance across active calibration slots. hact layout is [tokens,slots,512]; use calibration active slots.
        hc=hact[:1024].reshape(-1,512)
        ch=(hc.T@hc)/hc.shape[0]
        evh,vhfull=torch.linalg.eigh(ch)
        layerbytes=tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes
        layerout={'current_compressed_layer_bytes':int(layerbytes),'captured_input_variance':{},'configs':[],'wall_time_s':0}
        totalx=float(evx.sum());totalh=float(evh.sum())
        for name,rg,rd in CONFIGS:
            print('config',name,flush=True)
            vin=vxfull[:,-rg:].contiguous();vd=vhfull[:,-rd:].contiguous()
            capx=float(evx[-rg:].sum()/totalx);caph=float(evh[-rd:].sum()/totalh)
            ag,au,ad=coeffs(gate,up,down,vin,vd)
            pred,pact=eval_factored(x,ids,probs,vin,ag,au,vd,ad)
            predv=pred[1024:];refv=yref[1024:]
            # Exact validation slot error is recomputed on validation rows only.
            pa_val=active_reference(xval,ids[1024:],probs[1024:],gate,up,down,need_h=False)[1]
            predval_slot=eval_factored(xval,ids[1024:],probs[1024:],vin,ag,au,vd,ad)[1]
            aerr=active_err(predval_slot,pa_val)
            factor_elems=256*(1024*rg+2048*rd)+(2048*rg+512*rd)
            factor_bytes=int(2*factor_elems)
            bf16_bytes=int(256*(1024*2048+2048*512)*2)
            row={'config':name,'rg':rg,'rd':rd,'factor_bytes_bf16':factor_bytes,'structural_ratio_vs_bf16_experts':factor_bytes/bf16_bytes,'captured_input_variance_gate_up':capx,'captured_input_variance_down':caph,'routed_validation_error':summarize_err(predv,refv),'active_expert_output_validation_error':aerr,'basis_type':'activation covariance weighted by normalized routed probabilities; gate/up and down separate'}
            # random negative control at same ranks
            vinr,vdr=rand_basis_like(vin,vd,20261208+layer)
            agr,aur,adr=coeffs(gate,up,down,vinr,vdr)
            pr=eval_factored(xval,ids[1024:],probs[1024:],vinr,agr,aur,vdr,adr)[0]
            row['random_basis_control_routed_validation_error']=summarize_err(pr,refv)
            row['structural_ratio_vs_current_compressed_layer']=factor_bytes/layerbytes
            layerout['captured_input_variance'][name]={'gate_up':capx,'down':caph}
            layerout['configs'].append(row)
            del vin,vd,ag,au,ad,pred,pact,predv,pa_val,predval_slot,vinr,vdr,agr,aur,adr,pr
            torch.cuda.empty_cache()
        layerout['wall_time_s']=time.time()-t0
        res['layers'].append({'layer':layer,'result':layerout})
        out=ROOT/'results/parallel/agent4/asip_stageA_projection.json';out.write_text(json.dumps(res,indent=2)+'\n')
        del gate,up,down,router,x,ids,probs,yref,yact,hact,cx,evx,vxfull,hc,ch,evh,vhfull
        torch.cuda.empty_cache()
    print(json.dumps({'out':str(out)}))
if __name__=='__main__':main()
