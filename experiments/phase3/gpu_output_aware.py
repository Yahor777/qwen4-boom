#!/usr/bin/env python3
"""Output-aware g^2-weighted GPTQ pilot for Qwen4 MoE experts.

This is a bounded matrix/function-space research experiment. The GPTQ core is a
faithful matrix-level reproduction of public QMoE; end-to-end QMoE is not claimed.
"""
import csv,json,os,sys,time,zlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0,'experiments/phase3')
from qmoe_official_core import batch_gptq_qmoe,rtn_qmoe

ROOT=Path(__file__).resolve().parents[2]
CORE=Path('/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')
DUMP=Path('/home/ubuntu/data/phase3_activation_dump')
OUT=ROOT/'results/phase3/gpu'
LAYERS=[int(x) for x in os.environ.get("PHASE3_LAYERS","10,39").split(",")]
BATCH_EXPERTS=32
DAMP=0.1
MIN_CAL=128
MIN_VAL=64

def load_chunk(p):
    lines=p.with_suffix('.csv').read_text().splitlines();ne0,ne1,nb0,nb1=map(int,lines[1].split(','))
    raw=np.fromfile(p,dtype=np.uint8);out=np.empty((ne1,ne0),dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):out[row,idx]=np.frombuffer(raw[row*nb1+idx*nb0:row*nb1+idx*nb0+4],dtype=np.int32)[0]
    return out

def expert_out(x,g,u,d):
    gg=x@g.T;uu=x@u.T;h=torch.nn.functional.silu(gg)*uu
    return h,h@d.T

def cov_weighted(x,w=None):
    if w is None:return x.T@x
    return (x*w.reshape(-1,1)).T@x

def pack2bit_np(codes,bits):
    arr=codes.astype(np.int16)
    if bits=='ternary':arr=arr+1
    arr=arr.astype(np.uint8)
    return ((arr[:,0::4]<<6)|(arr[:,1::4]<<4)|(arr[:,2::4]<<2)|arr[:,3::4]).astype(np.uint8)

def physical_matrix(codes,scales,zeros,bits):
    # Research random-access container: packed 2-bit payload rows, fp16 scale+zero per row/group,
    # independent zlib blocks of four rows with a 12-byte block-table entry each.
    c=codes.detach().cpu().numpy()
    packed=pack2bit_np(c,bits)
    sc=scales.detach().cpu().numpy().astype(np.float16);ze=zeros.detach().cpu().numpy().astype(np.float16)
    blocks=[zlib.compress(packed[st:st+4].tobytes(),9) for st in range(0,packed.shape[0],4)]
    payload=sum(map(len,blocks));metadata=sc.nbytes+ze.nbytes+len(blocks)*12+128
    t0=time.perf_counter()
    for b in blocks:zlib.decompress(b)
    decode_ms=(time.perf_counter()-t0)*1000
    rows,cols=c.shape
    total=payload+metadata
    return {'bytes':int(total),'bits_per_weight':float(total*8/(rows*cols)),'decode_ms':decode_ms,'compressed_payload_bytes':int(payload),'metadata_bytes':int(metadata),'blocks':len(blocks)}

def load_all(tm,prefix,name,dev):
    t=tm[prefix+name]
    arr=np.stack([dequantize(np.array(t.data[e]),t.tensor_type) for e in range(256)]).astype(np.float32)
    return torch.tensor(arr,device=dev)

def quantile_safe(x,q):
    return float(x.quantile(q)) if x.numel() else None

def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    routing=json.load(open(ROOT/'results/parallel/agent4/routing_analysis.json'))
    posmeta={}
    for z in routing['token_ranges']:
        for p in range(z['content_start'],min(z['content_end'],7680)):posmeta[p]=(z['domain'],z['split'])
    calrows=np.array([p for p,(d,s) in posmeta.items() if s=='calibration'],dtype=np.int64)
    valrows=np.array([p for p,(d,s) in posmeta.items() if s=='heldout'],dtype=np.int64)
    domains={p:d for p,(d,s) in posmeta.items()}
    methods=['rtn','qmoe_unweighted','g2_weighted']
    bitslist=['ternary','2bit'];groups=[128,64]
    configs=[(m,b,g) for m in methods for b in bitslist for g in groups]
    all_rows=[];summary={'scope':'matrix-level official-QMoE-core output-aware pilot; no end-to-end QMoE claim','layers':[],'configs':[]}
    csvpath=OUT/'GPU_RESULTS.csv'
    for layer in LAYERS:
        print('layer',layer,flush=True)
        pre=f'blk.{layer}.'
        xall=torch.tensor(np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048)),device=dev)
        idsnp=np.concatenate([load_chunk(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin') for i in range(16)],0)
        idsall=torch.tensor(idsnp,device=dev,dtype=torch.long)
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        logits=xall@router.T;logits=logits-logits.max(dim=1,keepdim=True).values
        sm=torch.exp(logits);sm=sm/sm.sum(dim=1,keepdim=True)
        probsall=torch.gather(sm,1,idsall);probsall=probsall/probsall.sum(dim=1,keepdim=True)
        top1_overlap=float((torch.argmax(sm,1)==idsall[:,0]).float().mean())
        xcal=xall[calrows];xval=xall[valrows]
        idscal=idsall[calrows];idsval=idsall[valrows]
        probcal=probsall[calrows];probval=probsall[valrows]
        calcount=np.bincount(idsnp[calrows].reshape(-1),minlength=256)
        valcount=np.bincount(idsnp[valrows].reshape(-1),minlength=256)
        eligible=np.where((calcount>=MIN_CAL)&(valcount>=MIN_VAL))[0].astype(int).tolist()
        max_eligible=int(os.environ.get("PHASE3_MAX_ELIGIBLE","0"))
        if max_eligible: eligible=eligible[:max_eligible]
        print('eligible',len(eligible),flush=True)

        ga=load_all(tm,pre,'ffn_gate_exps.weight',dev);ua=load_all(tm,pre,'ffn_up_exps.weight',dev);da=load_all(tm,pre,'ffn_down_exps.weight',dev)
        # Reference validation cache for every expert and reference joint output.
        yref=torch.zeros((xval.shape[0],2048),device=dev)
        refcache={}
        for e in range(256):
            mask=(idsval==e);rowsmask=mask.any(1)
            n=int(rowsmask.sum())
            if n==0:continue
            rows=torch.nonzero(rowsmask,as_tuple=False).flatten()
            coef=(probval.float()*mask.float()).sum(1)[rows]
            xv=xval[rows]
            hv,yv=expert_out(xv,ga[e],ua[e],da[e])
            refcache[e]=(rows,coef,xv,yv)
            yref.index_add_(0,rows,coef.reshape(-1,1)*yv)
            del hv,xv,yv
        # Calibration hidden-state cache for eligible experts.
        calcache={}
        for e in eligible:
            mask=(idscal==e);rowsmask=mask.any(1)
            rows=torch.nonzero(rowsmask,as_tuple=False).flatten()
            coef=(probcal.float()*mask.float()).sum(1)[rows]
            xc=xcal[rows]
            gc=xc@ga[e].T;uc=xc@ua[e].T
            hc=torch.nn.functional.silu(gc)*uc
            calcache[e]=(rows,coef,xc,hc)
            del gc,uc

        cfgkeys=[f'{m}_{b}_g{g}' for m,b,g in configs]
        preds={k:yref.clone() for k in cfgkeys}
        layer_rows=[]
        for bstart in range(0,len(eligible),BATCH_EXPERTS):
            batch=eligible[bstart:bstart+BATCH_EXPERTS];B=len(batch)
            print('batch',bstart//BATCH_EXPERTS+1,'size',B,flush=True)
            # Build per-expert Hessians once for this batch.
            Hxu=torch.zeros((B,2048,2048),device=dev);Hxg=torch.zeros_like(Hxu)
            Hdu=torch.zeros((B,512,512),device=dev);Hdg=torch.zeros_like(Hdu)
            for bi,e in enumerate(batch):
                rows,coef,xc,hc=calcache[e]
                w2=coef*coef
                Hxu[bi]=cov_weighted(xc)/(2/max(1,xc.shape[0]))
                Hxg[bi]=cov_weighted(xc,w2)/(2/max(1,float(w2.sum())))
                Hdu[bi]=cov_weighted(hc)/(2/max(1,hc.shape[0]))
                Hdg[bi]=cov_weighted(hc,w2)/(2/max(1,float(w2.sum())))
            Wg=ga[batch].clone();Wu=ua[batch].clone();Wd=da[batch].clone()
            for method,bits,gs in configs:
                key=f'{method}_{bits}_g{gs}'
                if method=='rtn':
                    qg,cg,sg,zg=rtn_qmoe(Wg,bits,gs);qu,cu,su,zu=rtn_qmoe(Wu,bits,gs);qd,cd,sd,zd=rtn_qmoe(Wd,bits,gs)
                else:
                    Hx=Hxg if method=='g2_weighted' else Hxu
                    Hd=Hdg if method=='g2_weighted' else Hdu
                    qg,cg,sg,zg=batch_gptq_qmoe(Wg,Hx,bits,percdamp=DAMP,groupsize=gs)
                    qu,cu,su,zu=batch_gptq_qmoe(Wu,Hx,bits,percdamp=DAMP,groupsize=gs)
                    qd,cd,sd,zd=batch_gptq_qmoe(Wd,Hd,bits,percdamp=DAMP,groupsize=gs)
                # Evaluate every expert immediately; do not retain quantized weights.
                for bi,e in enumerate(batch):
                    if e not in refcache:continue
                    rows,coef,xv,yv=refcache[e]
                    hq,yq=expert_out(xv,qg[bi],qu[bi],qd[bi])
                    rel=((yq-yv).norm(dim=1)/(yv.norm(dim=1)+1e-20))
                    preds[key].index_add_(0,rows,coef.reshape(-1,1)*(yq-yv))
                    phys=[physical_matrix(cg[bi],sg[bi],zg[bi],bits),physical_matrix(cu[bi],su[bi],zu[bi],bits),physical_matrix(cd[bi],sd[bi],zd[bi],bits)]
                    pbytes=sum(p['bytes'] for p in phys);decode=sum(p['decode_ms'] for p in phys)
                    row={'layer':layer,'expert':e,'method':method,'bits':bits,'group_size':gs,'damping':DAMP if method!='rtn' else 0.0,'cal_active':int(calcount[e]),'val_active':int(valcount[e]),'expert_output_error_mean':float(rel.mean()),'expert_output_error_p95':quantile_safe(rel,.95),'expert_output_error_p99':quantile_safe(rel,.99),'physical_bytes':pbytes,'bits_per_parameter':pbytes*8/(3*2048*512),'decode_ms_zlib_python':decode,'router_weight_mean_cal':float(calcache[e][1].mean()),'router_weight_mean_val':float(coef.mean())}
                    layer_rows.append(row);all_rows.append(row)
                    del hq,yq,rel
                del qg,cg,sg,zg,qu,cu,su,zu,qd,cd,sd,zd
                torch.cuda.empty_cache()
            del Hxu,Hxg,Hdu,Hdg,Wg,Wu,Wd
            torch.cuda.empty_cache()
        # Joint mixture metrics for every configuration.
        layerout={'layer':layer,'router_top1_overlap':top1_overlap,'eligible_count':len(eligible),'eligible_experts':eligible,'expert_counts':{str(e):{'calibration':int(calcount[e]),'validation':int(valcount[e]),'status':'eligible' if e in eligible else 'blocked_insufficient_samples'} for e in range(256)},'mixture':{}}
        valpos=valrows
        for key,pred in preds.items():
            per=((pred-yref).norm(dim=1)/(yref.norm(dim=1)+1e-20))
            bydom={}
            for dom in sorted(set(domains[int(p)] for p in valpos)):
                idx=torch.tensor([i for i,p in enumerate(valpos) if domains[int(p)]==dom],device=dev)
                if len(idx):bydom[dom]={'mean':float(per[idx].mean()),'p95':float(per[idx].quantile(.95)),'p99':float(per[idx].quantile(.99))}
            layerout['mixture'][key]={'mean':float(per.mean()),'p95':float(per.quantile(.95)),'p99':float(per.quantile(.99)),'domains':bydom}
        summary['layers'].append(layerout)
        (OUT/'output_aware_raw.json').write_text(json.dumps(summary,indent=2)+'\n')
        del xall,idsall,router,logits,sm,probsall,xcal,xval,idscal,idsval,probcal,probval,ga,ua,da,yref,refcache,calcache,preds
        torch.cuda.empty_cache()
    # Aggregate config summary across both layers.
    for key in [f'{m}_{b}_g{g}' for m in methods for b in bitslist for g in groups]:
        means=[];p99=[]
        for L in summary['layers']:
            means.append(L['mixture'][key]['mean']);p99.append(L['mixture'][key]['p99'])
        rows=[r for r in all_rows if f"{r['method']}_{r['bits']}_g{r['group_size']}"==key]
        summary['configs'].append({'config':key,'mean_mixture_across_layers':sum(means)/len(means),'max_mixture_p99':max(p99),'mean_expert_output_error':sum(r['expert_output_error_mean'] for r in rows)/len(rows),'bits_per_parameter_range':[min(r['bits_per_parameter'] for r in rows),max(r['bits_per_parameter'] for r in rows)]})
    (OUT/'output_aware_raw.json').write_text(json.dumps(summary,indent=2)+'\n')
    fields=list(all_rows[0].keys())
    with open(csvpath,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_rows)
    print(json.dumps({'rows':len(all_rows),'csv':str(csvpath)}))
if __name__=='__main__':main()
