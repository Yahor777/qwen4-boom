#!/usr/bin/env python3
"""Implementation-accurate local router quantization screen on captured ffn_moe_in activations."""
import argparse, ctypes, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_qkv_gate_ggml_quant import sha256_path, load_qcap_rows, load_tensor, quantize_ggml, dequantize_ggml

def router_stats(x,w0,wq,device,topk=8,batch_size=1024):
    xt=torch.from_numpy(x).to(device)
    a=torch.from_numpy(w0).to(device);b=torch.from_numpy(wq).to(device)
    exact=[];overlap=[];sparse_l1=[];sparse_rell2=[];same_weight_l1=[];logit_abs=[];logit_rel2_num=0.0;logit_rel2_den=0.0
    with torch.no_grad():
      for st in range(0,xt.shape[0],batch_size):
        xx=xt[st:st+batch_size].float();y0=xx@a.T;yq=xx@b.T
        d=yq-y0;logit_rel2_num+=float(d.square().sum().cpu());logit_rel2_den+=float(y0.square().sum().cpu())
        i0=torch.topk(y0,topk,dim=1).indices;iq=torch.topk(yq,topk,dim=1).indices
        exact.extend((i0==iq).all(dim=1).cpu().numpy().tolist())
        inter=(i0.unsqueeze(2)==iq.unsqueeze(1)).any(dim=2).sum(dim=1).float()/topk
        overlap.extend(inter.cpu().numpy().tolist())
        p0=torch.softmax(y0,dim=1);pq=torch.softmax(yq,dim=1)
        w0s=torch.gather(p0,1,i0);w0s=w0s/w0s.sum(dim=1,keepdim=True)
        wqs=torch.gather(pq,1,iq);wqs=wqs/wqs.sum(dim=1,keepdim=True)
        v0=torch.zeros_like(p0);vq=torch.zeros_like(pq)
        v0.scatter_(1,i0,w0s);vq.scatter_(1,iq,wqs)
        dv=v0-vq
        sparse_l1.extend(dv.abs().sum(dim=1).cpu().numpy().tolist())
        sparse_rell2.extend((dv.square().sum(dim=1)/v0.square().sum(dim=1).clamp_min(1e-30)).sqrt().cpu().numpy().tolist())
        wq_at_i0=torch.gather(pq,1,i0);wq_at_i0=wq_at_i0/wq_at_i0.sum(dim=1,keepdim=True)
        same=(i0==iq).all(dim=1)
        sw=(w0s-wq_at_i0).abs().sum(dim=1)
        same_weight_l1.extend(sw[same].cpu().numpy().tolist())
        logit_abs.extend(d.abs().amax(dim=1).cpu().numpy().tolist())
    def q(v,p):return float(np.quantile(np.array(v),p)) if len(v) else None
    return {'router_logit_rel_l2':float(np.sqrt(logit_rel2_num/max(logit_rel2_den,1e-30))), 'router_logit_absmax_p90':q(logit_abs,.9),'router_logit_absmax_max':float(np.max(logit_abs)), 'top8_exact_fraction':float(np.mean(exact)), 'top8_overlap_mean':float(np.mean(overlap)), 'top8_overlap_p05':q(overlap,.05), 'sparse_weight_l1_mean':float(np.mean(sparse_l1)), 'sparse_weight_l1_p90':q(sparse_l1,.9), 'sparse_weight_rel_l2_mean':float(np.mean(sparse_rell2)), 'same_top8_weight_l1_mean':float(np.mean(same_weight_l1)) if same_weight_l1 else None, 'same_top8_fraction':float(np.mean(exact))}

def f16_round(w):return w.astype(np.float16).astype(np.float32)
def bf16_round(w):
    u=w.astype(np.float32).view(np.uint32);return ((u+0x8000)&0xffff0000).astype(np.uint32).view(np.float32)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--capture-map',required=True,help='layer:path,comma-separated');ap.add_argument('--artifact-dir',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True);os.makedirs(args.artifact_dir,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGMLQuantizationType
    lib=ctypes.CDLL('/home/ubuntu/build-llama-qwen4-cpu/bin/libggml-cpu.so')
    result={'schema':'qwen4boom.router-ggml-quant-local-screen.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'BOUNDED_LOCAL_ROUTER_SCREEN_NOT_DOWNSTREAM_OR_RUNTIME_PROOF','model':{'path':args.model,'sha256':sha256_path(args.model)},'method':'production F32 router weights are requantized/rounded and applied to real captured ffn_moe_in activations; sparse normalized routing vector compares both expert selection and weights','layers':{},'limitations':['two of forty layers in this screen; scan arithmetic assumes uniform router shape/type','qcap rows have no token IDs/positions','local routing mismatch is not a downstream quality measurement','existing captures are full-corpus rows, not document-split train/validation']}
    qspec=[('q8_0',GGMLQuantizationType.Q8_0,'quantize_row_q8_0'),('q6_K',GGMLQuantizationType.Q6_K,'quantize_row_q6_K'),('q4_K',GGMLQuantizationType.Q4_K,'quantize_row_q4_K')]
    for part in args.capture_map.split(','):
      layer_s,path=part.split(':',1);layer=int(layer_s);tensor=f'blk.{layer}.ffn_gate_inp.weight'
      w0,meta=load_tensor(args.model,tensor);x=load_qcap_rows(path)
      if x.shape[1]!=w0.shape[1]:raise ValueError(f'layer{layer}: width {x.shape[1]} vs weight {w0.shape}')
      ld={'tensor':tensor,'source_meta':meta,'rows':int(x.shape[0]),'capture_file':{'path':path,'sha256':sha256_path(path)},'baseline_bytes_per_layer':int(meta['stored_bytes']),'variants':{}}
      for qname,typ,fn in qspec:
        raw,qsec=quantize_ggml(w0,typ,fn,lib);wq=dequantize_ggml(raw,typ,w0.shape,lib);raw_path=os.path.join(args.artifact_dir,f'blk{layer}_router_{qname}.raw');raw.tofile(raw_path)
        ld['variants'][qname]={'type':qname,'bytes_per_layer':int(raw.nbytes),'sha256':hashlib.sha256(raw.data).hexdigest(),'quantize_seconds':qsec,'scan_reduction_bytes_per_layer':int(meta['stored_bytes']-raw.nbytes),'stats':router_stats(x,w0,wq,device)}
      for qname,fn,bytes_per in [('f16_round',f16_round,int(meta['stored_bytes']//2)),('bf16_round',bf16_round,int(meta['stored_bytes']//2))]:
        wq=fn(w0);ld['variants'][qname]={'type':qname,'bytes_per_layer':bytes_per,'scan_reduction_bytes_per_layer':int(meta['stored_bytes']-bytes_per),'stats':router_stats(x,w0,wq,device)}
      result['layers'][str(layer)]=ld;print('done layer',layer,flush=True)
    first=result['layers'][next(iter(result['layers']))]
    result['scan_impact']={'production_router_total_bytes_40_layers':83886080,'variants':{}}
    for q,v in first['variants'].items():result['scan_impact']['variants'][q]={'estimated_total_bytes_40_layers':v['bytes_per_layer']*40,'estimated_scan_reduction_bytes_per_token':83886080-v['bytes_per_layer']*40}
    with open(args.out,'w') as f:json.dump(result,f,indent=2);f.write('\n')
    print(args.out,flush=True)
if __name__=='__main__':main()
