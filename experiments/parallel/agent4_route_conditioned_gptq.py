#!/usr/bin/env python3
"""Route-conditioned ternary/2-bit GPTQ pilot on diverse activation captures."""
import json,os,sys,time,zlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0,'experiments/parallel')
import agent4_cross_expert as base
ROOT=Path(__file__).resolve().parents[2]
CORE=base.CORE;DUMP=Path('/home/ubuntu/data/phase2d_activation_dump')
LAYERS=[10,39];BATCH=256;GS=int(os.environ.get("QWEN_PHASE2D_GROUP_SIZE","128"))

def load_ids(p):return base.load_ids(p)

def load_chunk(p):
    lines=p.with_suffix('.csv').read_text().splitlines();ne0,ne1,nb0,nb1=map(int,lines[1].split(','))
    raw=np.fromfile(p,dtype=np.uint8);out=np.empty((ne1,ne0),dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):out[row,idx]=np.frombuffer(raw[row*nb1+idx*nb0:row*nb1+idx*nb0+4],dtype=np.int32)[0]
    return out

def expand_scales(shape,scales,gs):
    # scales [rows,groups]
    return torch.repeat_interleave(scales,gs,dim=1)

def quant_group(w,bits,gs,alpha):
    rows,cols=w.shape;ng=cols//gs
    wg=w.reshape(rows,ng,gs)
    if bits=='ternary':
        sc=wg.abs().amax(dim=2,keepdim=True).clamp_min(1e-8)*alpha;q=torch.round((wg/sc).clamp(-1,1));lo,hi=-1,1
    else:
        sc=(wg.abs().amax(dim=2,keepdim=True).clamp_min(1e-8)/2.0)*alpha;q=torch.round((wg/sc).clamp(-2,1));lo,hi=-2,1
    r=(q*sc).reshape(rows,cols);q=q.reshape(rows,cols);sc=sc.reshape(rows,ng)
    return q,r,sc

def choose_scale(w,xh,bits,gs):
    xs=xh[:min(256,xh.shape[0])];den=(xs@w.T).norm()+1e-20
    best=None
    for alpha in [0.5,0.75,1.0]:
        q,r,sc=quant_group(w,bits,gs,alpha);err=float((xs@(r-w).T).norm()/den)
        if best is None or err<best[0]:best=(err,alpha,q,r,sc)
    return best[2],best[3],best[4],{'alpha':best[1],'calibration_linear_relative_error':best[0]}

def gptq_group(w,xinp,bits,gs,scale_groups,damp_frac=0.01):
    # Single-pass simplified GPTQ using inverse-Hessian Cholesky compensation.
    xw=xinp;n=xw.shape[0];dim=xw.shape[1]
    h=(xw.T@xw)/max(n,1);diag=h.diagonal().mean().clamp_min(1e-12)
    h=h+torch.eye(dim,device=h.device)*(diag*damp_frac)
    hinv=torch.linalg.inv(h.double());hinv=(hinv+hinv.T)/2
    u=torch.linalg.cholesky(hinv,upper=True).float()
    sc=expand_scales(w.shape,scale_groups,gs)
    lo,hi=(-1,1) if bits=='ternary' else (-2,1)
    wq=w.clone();qmat=torch.empty_like(w)
    for j in range(dim):
        q=torch.round((wq[:,j]/sc[:,j]).clamp(lo,hi));qmat[:,j]=q
        err=(wq[:,j]-q*sc[:,j])/u[j,j].clamp_min(1e-12)
        if j+1<dim:wq[:,j+1:]-=err[:,None]*u[j,j+1:][None,:]
    return qmat,qmat*sc

def pack_vals(q,bits):
    if bits=='ternary':return (q.astype(np.int8)+1).astype(np.uint8),2
    return (q.astype(np.int8)+2).astype(np.uint8),2

def pack2bit_np(q,bits):
    arr,codebits=pack_vals(q,bits);c=arr.shape[1];assert c%4==0
    return ((arr[:,0::4]<<6)|(arr[:,1::4]<<4)|(arr[:,2::4]<<2)|arr[:,3::4]).astype(np.uint8)

def physical_sizes(q,rows,cols,ngroups,bits):
    packed=pack2bit_np(q,bits);payload=packed.nbytes
    scale_bytes=rows*ngroups*2
    blocks=[zlib.compress(packed[st:st+4].tobytes(),9) for st in range(0,packed.shape[0],4)]
    total=int(sum(map(len,blocks))+scale_bytes+len(blocks)*12+96)
    fixed=int(payload+scale_bytes+rows*4+96)
    t0=time.perf_counter()
    for b in blocks:zlib.decompress(b)
    decode_ms=(time.perf_counter()-t0)*1000
    return {'fixed2bit_bytes':fixed,'fixed2bit_bits_per_weight':fixed*8/(rows*cols),'zlib_4row_blocks_bytes':total,'zlib_4row_blocks_bits_per_weight':total*8/(rows*cols),'decode_ms_zlib_blocks_python_cpu':decode_ms,'scale_bytes':scale_bytes,'blocks':len(blocks)}

def expert_out(x,g,u,d):
    gg=x@g.T;uu=x@u.T;h=torch.nn.functional.silu(gg)*uu;return h,h@d.T

def load_act(layer):
    return np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048))

def main():
    torch.set_grad_enabled(False);dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    routing=json.load(open(ROOT/'results/parallel/agent4/routing_analysis.json'))
    ranges=routing['token_ranges']
    posmeta={}
    for z in ranges:
        for p in range(z['content_start'],min(z['content_end'],7680)):posmeta[p]=(z['domain'],z['split'])
    calrows=np.array([p for p,(d,s) in posmeta.items() if s=='calibration'],dtype=np.int64)
    valrows=np.array([p for p,(d,s) in posmeta.items() if s=='heldout'],dtype=np.int64)
    domains={p:d for p,(d,s) in posmeta.items()}
    res={'seed':20261208,'scope':'corrected route-conditioned simplified GPTQ pilot; reference mixed IQ2/IQ3 GGUF, not original BF16','group_size':GS,'layers':[]}
    for layer in LAYERS:
        print('layer',layer,flush=True);pre=f'blk.{layer}.'
        xall=torch.tensor(load_act(layer),device=dev)
        # use newly captured gate ids chunks, exactly aligned with x capture
        idsnp=np.concatenate([load_chunk(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin') for i in range(16)],0)
        idsall=torch.tensor(idsnp,device=dev,dtype=torch.long)
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        z=xall@router.T;z=z-z.max(dim=1,keepdim=True).values;sm=torch.exp(z);sm=sm/sm.sum(dim=1,keepdim=True)
        probsall=torch.gather(sm,1,idsall);probsall=probsall/probsall.sum(dim=1,keepdim=True)
        # routing capture sanity: top1 overlap
        top1=torch.argmax(sm,1);overlap=float((top1==idsall[:,0]).float().mean())
        xcal=xall[calrows];xval=xall[valrows];idscal=idsall[calrows];idsval=idsall[valrows];probcal=probsall[calrows];probval=probsall[valrows]
        counts=np.bincount(idsnp[calrows].reshape(-1),minlength=256);vcounts=np.bincount(idsnp[valrows].reshape(-1),minlength=256)
        ok=np.where((counts>=128)&(vcounts>=64))[0];order=ok[np.argsort(counts[ok])[::-1]]
        sel=[int(order[0]),int(order[len(order)//2]),int(order[-1])] if len(order)>=3 else []
        # load all experts once for reference joint
        def load_all(name):
            t=tm[pre+name];arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
            return torch.tensor(arr,device=dev)
        ga=load_all('ffn_gate_exps.weight');ua=load_all('ffn_up_exps.weight');da=load_all('ffn_down_exps.weight')
        yref=base.eval_joint(xval,idsval,probval,ga,ua,da)
        layerout={'layer':layer,'router_top1_overlap_sanity':overlap,'eligible_experts':len(ok),'selected':sel,'experts':{},'mixture':{}}
        compressed={m:{} for m in ['rtn','gptq_uncond','gptq_cond','gptq2_cond']}
        for e in sel:
            print('expert',e,flush=True)
            gate=torch.tensor(dequantize(np.array(tm[pre+'ffn_gate_exps.weight'].data[e]),tm[pre+'ffn_gate_exps.weight'].tensor_type).astype(np.float32),device=dev)
            up=torch.tensor(dequantize(np.array(tm[pre+'ffn_up_exps.weight'].data[e]),tm[pre+'ffn_up_exps.weight'].tensor_type).astype(np.float32),device=dev)
            down=torch.tensor(dequantize(np.array(tm[pre+'ffn_down_exps.weight'].data[e]),tm[pre+'ffn_down_exps.weight'].tensor_type).astype(np.float32),device=dev)
            maskc=(idscal==e).any(1);maskv=(idsval==e).any(1)
            xc=xcal[maskc];xv=xval[maskv]
            # conditional and unconditional hidden down inputs from reference gate/up
            gc=xcal@gate.T;uc=xcal@up.T;hall=torch.nn.functional.silu(gc)*uc
            hc=hall[maskc]
            edata={'cal_active':int(maskc.sum()),'val_active':int(maskv.sum()),'methods':{}}
            quantdata={}
            for bits in ['ternary','2bit']:
                for mname,w,xinput in [('gate',gate,xcal),('up',up,xcal),('down',down,hall)]:
                    key=(bits,mname)
                    q0,r0,sc_direct=quant_group(w,bits,GS,1.0)
                    # Direct RTN is unclipped max-abs. GPTQ scale clipping is selected on the matching calibration distribution.
                    xcond=xc if mname in ('gate','up') else hc
                    _,_,sc_uncond,si_uncond=choose_scale(w,xinput,bits,GS)
                    _,_,sc_cond,si_cond=choose_scale(w,xcond,bits,GS)
                    qgu,rgu=gptq_group(w,xinput,bits,GS,sc_uncond)
                    qgc,rgc=gptq_group(w,xcond,bits,GS,sc_cond)
                    edata['methods'].setdefault(mname,{})[bits]={'scale_unconditioned':si_uncond,'scale_conditioned':si_cond}
                    quantdata[(bits,mname,'rtn')]=(q0,r0);quantdata[(bits,mname,'gptq_uncond')]=(qgu,rgu);quantdata[(bits,mname,'gptq_cond')]=(qgc,rgc)
            # Store compressed tensors by method for joint replacement and evaluate individual output.
            methodmap={'rtn':'rtn','gptq_uncond':'gptq_uncond','gptq_cond':'gptq_cond','gptq2_cond':'gptq_cond'}
            href,yrefe=expert_out(xval,gate,up,down)
            for meth in compressed:
                bits='2bit' if meth=='gptq2_cond' else 'ternary'
                mm=methodmap[meth]
                qg=quantdata[(bits,'gate',mm)][1];qu=quantdata[(bits,'up',mm)][1];qd=quantdata[(bits,'down',mm)][1]
                hq,yq=expert_out(xval,qg,qu,qd)
                if int(maskv.sum()):aerr=float((((yq-yrefe).norm(dim=1)/(yrefe.norm(dim=1)+1e-20))[maskv]).mean())
                else:aerr=None
                compressed[meth][e]=(yq-yrefe)
                phys=0;decode=0
                for mn in ['gate','up','down']:
                    qraw,rec=quantdata[(bits,mn,mm)]
                    qmat=qraw.cpu().numpy().astype(np.int8);ps=physical_sizes(qmat,qmat.shape[0],qmat.shape[1],qmat.shape[1]//GS,bits);phys+=ps['zlib_4row_blocks_bytes'];decode+=ps['decode_ms_zlib_blocks_python_cpu']
                    orig={'gate':gate,'up':up,'down':down}[mn]
                    ps['matrix_relative_frobenius_error']=float((rec-orig).norm()/(orig.norm()+1e-20));ps['zero_fraction']=float((qraw==0).float().mean())
                    edata['methods'][mn][bits][mm+'_physical']=ps
                edata.setdefault('output',{})[meth]={'active_output_error':aerr,'physical_zlib_block_bytes':phys,'physical_bits_per_original_parameter':phys*8/(3*2048*512),'decode_ms':decode}
                del hq,yq
            layerout['experts'][str(e)]=edata
            del quantdata
            del gate,up,down,gc,uc,hall,xc,xv,hc,href,yrefe
            torch.cuda.empty_cache()
        # simultaneous replacement of all selected experts
        for meth in compressed:
            pred=yref.clone()
            for e,delta in compressed[meth].items():
                mask=(idsval==e);coef=(probval.float()*mask).sum(1);pred=pred+coef.reshape(-1,1)*delta
            per=((pred-yref).norm(dim=1)/(yref.norm(dim=1)+1e-20))
            bydom={}
            validx=valrows
            for dom in sorted(set(domains[int(p)] for p in validx)):
                idx=torch.tensor([i for i,p in enumerate(validx) if domains[int(p)]==dom],device=dev)
                if len(idx):bydom[dom]={'mean':float(per[idx].mean()),'p95':float(per[idx].quantile(.95)),'p99':float(per[idx].quantile(.99))}
            layerout['mixture'][meth]={'mean':float(per.mean()),'p95':float(per.quantile(.95)),'p99':float(per.quantile(.99)),'domains':bydom}
        res['layers'].append(layerout)
        out=ROOT/f'results/parallel/phase2d/routed_gptq_results_g{GS}.json';out.write_text(json.dumps(res,indent=2)+'\n')
        del xall,idsall,router,z,sm,probsall,xcal,xval,idscal,idsval,probcal,probval,ga,ua,da,yref
        torch.cuda.empty_cache()
    print(json.dumps({'out':str(out)}))
if __name__=='__main__':main()
