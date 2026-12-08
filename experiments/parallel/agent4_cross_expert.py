#!/usr/bin/env python3
"""Cross-expert weight/function redundancy screen using real captured activations."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
ROOT=Path(__file__).resolve().parents[2]
CORE=Path('/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')
DUMP=Path('/home/ubuntu/data/qwen4_activation_dump_2048')
LAYERS=[0,10,39]
MAXTOK=1024
BATCH=256
SEED=20261208

def load_ids(base):
    lines=base.with_suffix('.csv').read_text().splitlines();ne0,ne1,nb0,nb1=map(int,lines[1].split(','))
    raw=np.fromfile(base.with_suffix('.bin'),dtype=np.uint8);out=np.empty((ne1,ne0),dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):out[row,idx]=np.frombuffer(raw[row*nb1+idx*nb0:row*nb1+idx*nb0+4],dtype=np.int32)[0]
    return out

def expert_fn(x,gate,up,down):
    # x [n,2048], gate/up [E,512,2048], down [E,2048,512]
    g=torch.einsum('nd,epd->enp',x,gate)
    u=torch.einsum('nd,epd->enp',x,up)
    h=torch.nn.functional.silu(g)*u
    return torch.einsum('enp,eop->eno',h,down)

def joint_from_y(y,ids,probs):
    # y [E,n,O], ids/probs [n,8]
    n=ids.shape[0];tok=torch.arange(n,device=y.device).repeat_interleave(8)
    flat=ids.reshape(-1)
    got=y[flat,tok].reshape(n,8,y.shape[-1])
    return (got*probs.reshape(n,8,1)).sum(1)

def eval_joint(x,ids,probs,gate,up,down,batch=BATCH):
    outs=[]
    for st in range(0,x.shape[0],batch):
        xb=x[st:st+batch];ib=ids[st:st+batch];pb=probs[st:st+batch]
        y=expert_fn(xb,gate,up,down)
        outs.append(joint_from_y(y,ib,pb))
        del y
    return torch.cat(outs,0)

def relerr_rows(pred,ref):
    return ((pred-ref).norm(dim=1)/(ref.norm(dim=1)+1e-20)).mean().item()

def qquant(w,bits):
    shape=w.shape;flat=w.reshape(-1,w.shape[-1]);qmax=2**(bits-1)-1
    scale=flat.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)/qmax
    q=torch.round((flat/scale).clamp(-qmax,qmax))
    return (q*scale).reshape(shape)

def storage_quant(w,bits):
    rows=int(np.prod(w.shape[:-1]));vals=w.shape[-1];total=rows*vals
    return int((total*bits+7)//8+rows*2+64)

def lowrank_approx(w,q):
    # batched randomized SVD; w [E,out,in]
    u,s,v=torch.svd_lowrank(w,q=q,niter=2)
    return (u*s.unsqueeze(1)) @ v.transpose(1,2)

def lowrank_bytes_per_expert(q):
    coeff=3*q*(512+2048)+3*q
    return int(coeff*2+128)

def shared_reconstruct(gate,up,down,vin,vout):
    # shared input basis vin [2048,r] for gate/up; output basis vout [2048,r] for down
    cg=torch.einsum('epd,dr->epr',gate,vin);gh=torch.einsum('epr,dr->epd',cg,vin)
    cu=torch.einsum('epd,dr->epr',up,vin);uh=torch.einsum('epr,dr->epd',cu,vin)
    cd=torch.einsum('or,eop->erp',vout,down);dh=torch.einsum('or,erp->eop',vout,cd)
    return gh,uh,dh

def analyze_pairwise(y,ids,topn=32):
    # y [E,n,O] on heldout inputs; compare flattened function outputs and per-token replacement error
    counts=np.bincount(np.array(ids.reshape(-1).cpu()),minlength=256);order=np.argsort(counts)[::-1]
    sel=np.concatenate([order[:16],order[16:48:4],order[-16:]]).astype(int)[:topn]
    ys=y[sel].float();flat=ys.reshape(len(sel),-1)
    norm=flat.norm(dim=1,keepdim=True)+1e-20
    cos=(flat@flat.T)/(norm@norm.T)
    pairs=[]
    for i in range(len(sel)):
        for j in range(i+1,len(sel)):
            a=ys[i];b=ys[j]
            repl=((a-b).norm(dim=1)/(a.norm(dim=1)+1e-20)).mean().item()
            pairs.append({'expert_a':int(sel[i]),'expert_b':int(sel[j]),'output_cosine_flat':float(cos[i,j].item()),'mean_replacement_relative_error':float(repl),'count_a':int(counts[sel[i]]),'count_b':int(counts[sel[j]])})
    pairs.sort(key=lambda z:z['mean_replacement_relative_error'])
    return {'selected_experts':list(map(int,sel)),'lowest_replacement_error_pairs':pairs[:20],'median_replacement_relative_error':float(np.median([p['mean_replacement_relative_error'] for p in pairs]))}

def main():
    assert torch.cuda.is_available()
    torch.set_grad_enabled(False)
    dev='cuda';rng=np.random.default_rng(SEED)
    reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    result={'seed':SEED,'layers':LAYERS,'tokens_per_layer':MAXTOK,'split':'first 512 calibration, next 512 held-out; activations are real captured English WikiText teacher-forced inputs','reference':'dequantized IQ3_XXS GGUF experts, not original BF16','results':[],'gpu':torch.cuda.get_device_name(0)}
    outpath=ROOT/'results/parallel/agent4/cross_expert_redundancy.json'
    for layer in LAYERS:
        lt0=time.time();pre=f'blk.{layer}.'
        print('layer',layer,'load',flush=True)
        def load_t(name):
            t=tm[pre+name]
            arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
            return torch.tensor(arr,device=dev)
        gate=load_t('ffn_gate_exps.weight');up=load_t('ffn_up_exps.weight');down=load_t('ffn_down_exps.weight')
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        x=np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048))[:MAXTOK]
        idsnp=load_ids(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids')[:MAXTOK]
        x=torch.tensor(x,device=dev);ids=torch.tensor(idsnp,device=dev,dtype=torch.long)
        z=x@router.T;z=z-z.max(dim=1,keepdim=True).values;sm=torch.exp(z);sm=sm/sm.sum(dim=1,keepdim=True)
        probs=torch.gather(sm,1,ids);probs=probs/probs.sum(dim=1,keepdim=True)
        print('layer',layer,'reference',flush=True)
        yref=eval_joint(x,ids,probs,gate,up,down)
        # pairwise function similarity on heldout first 256 rows of heldout segment
        xhe=x[512:768];ihe=ids[512:768]
        yhe=expert_fn(xhe,gate,up,down)
        pair=analyze_pairwise(yhe,ihe)
        del yhe,xhe,ihe
        # shared covariance bases from all 256 experts in the layer
        print('layer',layer,'bases',flush=True)
        cin=(torch.einsum('epd,epc->dc',gate,gate)+torch.einsum('epd,epc->dc',up,up))/256.0
        cout=torch.einsum('eop,eqp->oq',down,down)/256.0
        evals_in,vinfull=torch.linalg.eigh(cin);evals_out,voutfull=torch.linalg.eigh(cout)
        shared=[]
        for r in [8,16,32,64,128]:
            vin=vinfull[:,-r:].contiguous();vout=voutfull[:,-r:].contiguous()
            gh,uh,dh=shared_reconstruct(gate,up,down,vin,vout)
            pred=eval_joint(x,ids,probs,gh,uh,dh)
            err=relerr_rows(pred,yref);err_eval=relerr_rows(pred[512:],yref[512:]);err_cal=relerr_rows(pred[:512],yref[:512])
            coeff_bytes=256*(1536*r*2);basis_bytes=(4096*r*2);meta=256*64
            total=coeff_bytes+basis_bytes+meta
            shared.append({'rank':r,'joint_rel_err_all':err,'joint_rel_err_calibration':err_cal,'joint_rel_err_heldout':err_eval,'physical_bytes_selected_layer_group':int(total),'bytes_per_expert_amortized':int(total//256),'storage_ratio_vs_current':float(total/(tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes))})
            del gh,uh,dh,pred
        # independent low-rank baselines q matched around shared r64/r128
        independent=[]
        for q in [13,26]:
            gl=lowrank_approx(gate,q);ul=lowrank_approx(up,q);dl=lowrank_approx(down,q)
            pred=eval_joint(x,ids,probs,gl,ul,dl)
            err=relerr_rows(pred,yref);err_eval=relerr_rows(pred[512:],yref[512:])
            total=256*lowrank_bytes_per_expert(q)
            independent.append({'rank_per_matrix':q,'joint_rel_err_all':err,'joint_rel_err_heldout':err_eval,'physical_bytes_selected_layer_group':int(total),'bytes_per_expert':lowrank_bytes_per_expert(q),'storage_ratio_vs_current':float(total/(tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes)),'note':'batched randomized truncated SVD, approximate not exact'})
            del gl,ul,dl,pred
        # independent uniform quantization baselines
        quant=[]
        for bits in [2,3]:
            gq=qquant(gate,bits);uq=qquant(up,bits);dq=qquant(down,bits)
            pred=eval_joint(x,ids,probs,gq,uq,dq)
            err=relerr_rows(pred,yref);err_eval=relerr_rows(pred[512:],yref[512:])
            total=256*(storage_quant(gate[0],bits)+storage_quant(up[0],bits)+storage_quant(down[0],bits))
            quant.append({'bits':bits,'joint_rel_err_all':err,'joint_rel_err_heldout':err_eval,'physical_bytes_selected_layer_group':int(total),'bytes_per_expert':int(total//256),'storage_ratio_vs_current':float(total/(tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes))})
            del gq,uq,dq,pred
        counts=np.bincount(idsnp.reshape(-1),minlength=256);order=np.argsort(counts)[::-1]
        layerbytes=tm[pre+'ffn_gate_exps.weight'].n_bytes+tm[pre+'ffn_up_exps.weight'].n_bytes+tm[pre+'ffn_down_exps.weight'].n_bytes
        result['results'].append({'layer':layer,'unique_active_experts':int((counts>0).sum()),'top32_coverage':float(counts[order[:32]].sum()/counts.sum()),'reference_bytes':int(layerbytes),'reference_bytes_per_expert':int(layerbytes//256),'pairwise_function_similarity':pair,'shared_basis':shared,'independent_lowrank':independent,'independent_quantization':quant,'wall_time_s':time.time()-lt0})
        outpath.write_text(json.dumps(result,indent=2)+'\n')
        print('layer',layer,'done',time.time()-lt0,flush=True)
        del gate,up,down,router,x,ids,probs,yref,cin,cout,evals_in,vinfull,evals_out,voutfull
        torch.cuda.empty_cache()
    outpath.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'out':str(outpath)}))
if __name__=='__main__':main()
