#!/usr/bin/env python3
"""Small activation-aware ternary GPTQ screen for selected Qwen4 experts."""
import json,sys,time,zlib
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
LAYERS=[10,39]
BATCH=256

def load_ids(p):return base.load_ids(p)

def ternary_params(w):
    scale=w.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)
    return scale

def quant_ternary(w,scale):
    q=torch.round((w/scale).clamp(-1,1))
    return q,q*scale

def choose_activation_scale(w,xh,base_scale):
    # Small calibration-only grid search. It chooses a per-matrix multiplier of row maxabs scales.
    xs=xh[:min(256,xh.shape[0])]
    den=(xs@w.T).norm()+1e-20
    best=None
    for alpha in [0.25,0.5,0.75,1.0,1.25]:
        sc=base_scale*alpha
        q=torch.round((w/sc).clamp(-1,1));r=q*sc
        err=float((xs@(r-w).T).norm()/den)
        if best is None or err<best[0]:best=(err,alpha,sc)
    return best[2],{'alpha':best[1],'calibration_linear_relative_error':best[0]}

def gptq_ternary(w,xinp,weights=None,damp_frac=0.01,scale_override=None):
    """Simplified GPTQ with per-row symmetric ternary grid, all columns one pass."""
    if weights is None:
        xw=xinp
    else:
        xw=xinp*weights.sqrt().reshape(-1,1)
    n=xw.shape[0];dim=xw.shape[1]
    h=(xw.T@xw)/max(n,1)
    diag=h.diagonal().mean().clamp_min(1e-12)
    h=h+torch.eye(dim,device=h.device)*(diag*damp_frac)
    hinv=torch.linalg.inv(h.double())
    hinv=(hinv+hinv.T)/2
    # GPTQ uses the upper Cholesky factor of the inverse Hessian for compensation.
    hinv_chol=torch.linalg.cholesky(hinv,upper=True).float()
    scale=ternary_params(w) if scale_override is None else scale_override
    wq=w.clone();qmat=torch.empty_like(w)
    for j in range(dim):
        q=torch.round((wq[:,j]/scale[:,0]).clamp(-1,1))
        qmat[:,j]=q
        err=(wq[:,j]-q*scale[:,0])/hinv_chol[j,j].clamp_min(1e-12)
        if j+1<dim:
            wq[:,j+1:]-=err[:,None]*hinv_chol[j,j+1:][None,:]
    return qmat,qmat*scale,scale

def matrix_relerr(a,b):
    return float((a-b).norm()/(b.norm()+1e-20))

def expert_outputs(x,gate,up,down):
    g=x@gate.T;u=x@up.T;h=torch.nn.functional.silu(g)*u;return h,h@down.T

def pack2bit_np(q):
    arr=(q.astype(np.int8)+1).astype(np.uint8)
    c=arr.shape[1]
    assert c%4==0
    return ((arr[:,0::4]<<6)|(arr[:,1::4]<<4)|(arr[:,2::4]<<2)|arr[:,3::4]).astype(np.uint8)

def unpack2bit_np(packed,cols):
    out=np.empty((packed.shape[0],cols),dtype=np.uint8)
    out[:,0::4]=(packed>>6)&3;out[:,1::4]=(packed>>4)&3;out[:,2::4]=(packed>>2)&3;out[:,3::4]=packed&3
    return out

def physical_sizes(q,rows):
    packed=pack2bit_np(q)
    payload=packed.nbytes
    scales=rows*2
    fixed=int(payload+scales+rows*4+64)
    whole=zlib.compress(packed.tobytes(),9)
    # 4-row random-access blocks; length+offset metadata per block.
    blocks=[]
    for st in range(0,packed.shape[0],4):blocks.append(zlib.compress(packed[st:st+4].tobytes(),9))
    nblocks=len(blocks)
    block_total=int(sum(map(len,blocks))+scales+nblocks*12+64)
    t0=time.perf_counter()
    for _ in range(3):unpack2bit_np(packed,packed.shape[1]*4)
    fixed_decode_ms=(time.perf_counter()-t0)/3*1000
    t0=time.perf_counter()
    for _ in range(3):zlib.decompress(whole)
    zlib_whole_decode_ms=(time.perf_counter()-t0)/3*1000
    t0=time.perf_counter()
    for _ in range(3):
        for b in blocks:zlib.decompress(b)
    zlib_block_decode_ms=(time.perf_counter()-t0)/3*1000
    return {'fixed2bit_bytes':fixed,'fixed2bit_bits_per_weight':fixed*8/(rows*packed.shape[1]*4),'zlib_whole_bytes':int(len(whole)+scales+64),'zlib_whole_bits_per_weight':(len(whole)+scales+64)*8/(rows*packed.shape[1]*4),'zlib_4row_blocks_bytes':block_total,'zlib_4row_blocks_bits_per_weight':block_total*8/(rows*packed.shape[1]*4),'zlib_whole_compressed_payload_bytes':len(whole),'zlib_block_payload_bytes':int(sum(map(len,blocks))),'fixed2bit_unpack_decode_ms_measured_numpy_cpu':fixed_decode_ms,'zlib_whole_decompress_ms_measured_python_cpu':zlib_whole_decode_ms,'zlib_4row_blocks_decompress_ms_measured_python_cpu':zlib_block_decode_ms,'decode_metadata_note':'fixed2bit includes fp16 row scales, uint32 row offsets, 64-byte header; zlib block format includes fp16 scales, uint64 offset+uint32 length per 4-row block, 64-byte header'}

def slot_weights(ids,probs,expert):
    mask=(ids==expert)
    return (probs.float()*mask).sum(dim=1),mask.any(dim=1)

def main():
    torch.set_grad_enabled(False);dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    res={'seed':20261208,'scope':'selected experts only; reference is dequantized mixed IQ2/IQ3 GGUF, not original BF16','split':'rows 0-1023 calibration, rows 1024-2047 validation','layers':[]}
    for layer in LAYERS:
        lt=time.time();pre=f'blk.{layer}.';print('layer',layer,flush=True)
        def load_one(name,e):
            t=tm[pre+name]
            return torch.tensor(dequantize(np.array(t.data[e]),t.tensor_type).astype(np.float32),device=dev)
        def load_all(name):
            t=tm[pre+name];arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
            return torch.tensor(arr,device=dev)
        x=torch.tensor(np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048))[:2048],device=dev)
        idsnp=load_ids(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids')[:2048];ids=torch.tensor(idsnp,device=dev,dtype=torch.long)
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        z=x@router.T;z=z-z.max(dim=1,keepdim=True).values;sm=torch.exp(z);sm=sm/sm.sum(dim=1,keepdim=True)
        probs=torch.gather(sm,1,ids);probs=probs/probs.sum(dim=1,keepdim=True)
        counts=np.bincount(idsnp[:1024].reshape(-1),minlength=256);order=np.argsort(counts)[::-1]
        nonzero=np.array([e for e in order if counts[e]>0]);sel=[int(nonzero[0]),int(nonzero[len(nonzero)//2]),int(nonzero[-1])]
        # full reference joint output for validation only
        gate_all=load_all('ffn_gate_exps.weight');up_all=load_all('ffn_up_exps.weight');down_all=load_all('ffn_down_exps.weight')
        xval=x[1024:];idsv=ids[1024:];probsv=probs[1024:]
        yref_joint=base.eval_joint(xval,idsv,probsv,gate_all,up_all,down_all)
        del gate_all,up_all,down_all;torch.cuda.empty_cache()
        xcal=x[:1024];idsc=ids[:1024];probsc=probs[:1024]
        layerout={'layer':layer,'selected_experts':[],'current_tensor_bytes_per_expert':{},'wall_time_s':0}
        for suff in ['ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight']:
            layerout['current_tensor_bytes_per_expert'][suff]=int(tm[pre+suff].n_bytes//256)
        for e in sel:
            print('expert',e,flush=True)
            gate=load_one('ffn_gate_exps.weight',e);up=load_one('ffn_up_exps.weight',e);down=load_one('ffn_down_exps.weight',e)
            sw,active=slot_weights(idsc,probsc,e)
            # Compute exact hidden inputs for all calibration rows under reference gate/up. GPTQ uses unweighted activation covariance.
            g=xcal@gate.T;u=xcal@up.T;hcal=torch.nn.functional.silu(g)*u
            hval_inputs,_=expert_outputs(xval,gate,up,down)
            edata={'expert':e,'frequency_rank_calibration':int(np.where(order==e)[0][0]),'calibration_slot_count':int(counts[e]),'calibration_probability_mass':float(sw.sum()),'matrices':{},'output':{}}
            qs={};methods={}
            for mname,w,xh in [('gate',gate,xcal),('up',up,xcal),('down',down,hcal)]:
                # Direct RTN
                base_scale=ternary_params(w);scale,scaleinfo=choose_activation_scale(w,xh,base_scale)
                qd,rd=quant_ternary(w,scale)
                # GPTQ uses unweighted calibration activation covariance. This avoids rank collapse for rare experts; routing-frequency metadata is reported separately.
                qg,rg,scaleg=gptq_ternary(w,xh,None,scale_override=scale)
                methods[mname]={'rtn':(qd,rd,scale),'gptq':(qg,rg,scaleg)}
                edata.setdefault('scale_selection',{})[mname]=scaleinfo
                rows=w.shape[0]
                edata['matrices'][mname]={}
                for meth,(q,r,sc) in methods[mname].items():
                    qcpu=q.cpu().numpy().astype(np.int8)
                    sizes=physical_sizes(qcpu,rows)
                    xv=xval if mname in ('gate','up') else hval_inputs
                    linerr=float((xv@(r-w).T).norm()/((xv@w.T).norm()+1e-20))
                    edata['matrices'][mname][meth]={'matrix_relative_frobenius_error':matrix_relerr(r,w),'activation_weighted_linear_validation_relative_error':linerr,'zero_fraction':float((q==0).float().mean()),'scale_rule':'per-row symmetric ternary; one alpha multiplier per matrix selected on first 256 calibration rows','physical':sizes}
                    del qcpu
                del qd,rd,qg,rg,scale,scaleg
            # Evaluate on validation rows. Reference expert outputs for all validation rows.
            href,yref=expert_outputs(xval,gate,up,down)
            swv,activev=slot_weights(idsv,probsv,e)
            activeidx=torch.nonzero(activev).reshape(-1)
            for meth in ['rtn','gptq']:
                qg,ug,dg=methods['gate'][meth][1],methods['up'][meth][1],methods['down'][meth][1]
                hq,yq=expert_outputs(xval,qg,ug,dg)
                per_expert_all=((yq-yref).norm(dim=1)/(yref.norm(dim=1)+1e-20))
                if len(activeidx):
                    experr=float(per_expert_all[activeidx].mean())
                else:experr=None
                # replace contribution in reference joint output for slots selecting this expert
                mask=(idsv==e)
                coef=(probsv.float()*mask).sum(dim=1)
                jp=yref_joint+coef.reshape(-1,1)*(yq-yref)
                jerr=((jp-yref_joint).norm(dim=1)/(yref_joint.norm(dim=1)+1e-20)).mean().item()
                edata['output'][meth]={'active_expert_output_relative_error_mean_validation':experr,'active_rows_validation':int(len(activeidx)),'routed_joint_output_relative_error_mean_validation_when_only_this_expert_replaced':jerr,'physical_total_bytes':sum(edata['matrices'][m][meth]['physical']['fixed2bit_bytes'] for m in ['gate','up','down']),'physical_total_bits_per_weight':sum(edata['matrices'][m][meth]['physical']['fixed2bit_bytes'] for m in ['gate','up','down'])*8/(3*2048*512),'zlib_whole_total_bytes':sum(edata['matrices'][m][meth]['physical']['zlib_whole_bytes'] for m in ['gate','up','down']),'zlib_whole_bits_per_weight':sum(edata['matrices'][m][meth]['physical']['zlib_whole_bytes'] for m in ['gate','up','down'])*8/(3*2048*512),'zlib_4row_blocks_total_bytes':sum(edata['matrices'][m][meth]['physical']['zlib_4row_blocks_bytes'] for m in ['gate','up','down']),'zlib_4row_blocks_bits_per_weight':sum(edata['matrices'][m][meth]['physical']['zlib_4row_blocks_bytes'] for m in ['gate','up','down'])*8/(3*2048*512)}
                del hq,yq,jp
            edata['output']['baseline_iq2_iq3']={'matrix_relative_frobenius_error':0.0,'active_expert_output_relative_error_mean_validation':0.0,'routed_joint_output_relative_error_mean_validation':0.0,'physical_total_bytes':sum(layerout['current_tensor_bytes_per_expert'].values()),'physical_total_bits_per_weight':sum(layerout['current_tensor_bytes_per_expert'].values())*8/(3*2048*512),'note':'baseline is the reference itself, so zero error is tautological'}
            layerout['selected_experts'].append(edata)
            del gate,up,down,g,u,hcal
            torch.cuda.empty_cache()
        layerout['wall_time_s']=time.time()-lt
        res['layers'].append(layerout)
        out=ROOT/'results/parallel/agent4_qmoe/qmoe_ternary_screen.json';out.write_text(json.dumps(res,indent=2)+'\n')
        del x,ids,probs,router,xval,idsv,probsv,yref_joint,xcal,idsc,probsc
        torch.cuda.empty_cache()
    print(json.dumps({'out':str(out)}))
if __name__=='__main__':main()
