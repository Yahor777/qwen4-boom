#!/usr/bin/env python3
"""Implementation-accurate local activation screen for recurrent ssm_out quantization."""
import argparse, ctypes, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_qkv_gate_ggml_quant import sha256_path, load_qcap_rows, load_tensor, quantize_ggml, dequantize_ggml, batch_stats


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--capture-root',required=True)
    ap.add_argument('--artifact-dir',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--layers',default='0,10,20,30,38')
    args=ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True)
    os.makedirs(args.artifact_dir,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGMLQuantizationType
    lib=ctypes.CDLL('/home/ubuntu/build-llama-qwen4-cpu/bin/libggml-cpu.so')
    qspec=[
        ('q3_K',GGMLQuantizationType.Q3_K,'quantize_row_q3_K'),
        ('q4_K',GGMLQuantizationType.Q4_K,'quantize_row_q4_K'),
        ('q5_K',GGMLQuantizationType.Q5_K,'quantize_row_q5_K'),
        ('q6_K_requant',GGMLQuantizationType.Q6_K,'quantize_row_q6_K'),
    ]
    layers=[int(x) for x in args.layers.split(',')]
    result={'schema':'qwen4boom.ssmout-ggml-quant-local-screen.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'BOUNDED_LOCAL_LINEAR_OPERATOR_SCREEN_NOT_DOWNSTREAM_OR_RUNTIME_PROOF','model':{'path':args.model,'sha256':sha256_path(args.model)},'method':'production Q6_K recurrent ssm_out weights are dequantized, requantized with exact ggml reference quantizers, and applied to real captured final_output activations; q6_requant is mechanics control, not quality evidence','layers':{},'limitations':['qcap rows do not embed token IDs/positions; local operator screen only','uniform quantizers are implementable as single GGUF tensors, but downstream compounding over 30 recurrent layers is unmeasured','5 of 30 recurrent layers measured; scan arithmetic assumes same shape/type across layers']}
    for layer in layers:
        tensor=f'blk.{layer}.ssm_out.weight'
        w0,meta=load_tensor(args.model,tensor)
        train_path=os.path.join(args.capture_root,'train',f'final_output-{layer}.qcap')
        val_path=os.path.join(args.capture_root,'heldout',f'final_output-{layer}.qcap')
        xtrain=load_qcap_rows(train_path);xval=load_qcap_rows(val_path)
        if xtrain.shape[1]!=w0.shape[1]:
            raise ValueError(f'layer{layer}: activation width {xtrain.shape[1]} != weight width {w0.shape[1]}')
        ld={'tensor':tensor,'source_meta':meta,'train_rows':int(xtrain.shape[0]),'validation_rows':int(xval.shape[0]),'capture_files':{'train':{'path':train_path,'sha256':sha256_path(train_path)},'validation':{'path':val_path,'sha256':sha256_path(val_path)}},'baseline_bytes_per_layer':int(meta['stored_bytes']),'variants':{}}
        for qname,typ,fn_name in qspec:
            raw,qsec=quantize_ggml(w0,typ,fn_name,lib)
            wq=dequantize_ggml(raw,typ,w0.shape,lib)
            raw_path=os.path.join(args.artifact_dir,f'blk{layer}_ssm_out_{qname}.raw')
            raw.tofile(raw_path)
            ld['variants'][qname]={'type':qname,'bytes_per_layer':int(raw.nbytes),'sha256':hashlib.sha256(raw.data).hexdigest(),'quantize_seconds':qsec,'scan_reduction_bytes_per_layer':int(meta['stored_bytes']-raw.nbytes),'train':batch_stats(xtrain,w0,wq,device),'validation':batch_stats(xval,w0,wq,device)}
            print('done',layer,qname,ld['variants'][qname]['validation']['rel_l2'],flush=True)
        result['layers'][str(layer)]=ld
    first=result['layers'][str(layers[0])]
    result['scan_impact']={'layers_measured':layers,'production_ssm_out_total_bytes_30_layers':206438400,'variants':{}}
    for qname in first['variants']:
        per=first['variants'][qname]['bytes_per_layer']
        result['scan_impact']['variants'][qname]={'estimated_total_bytes_30_layers':int(per*30),'estimated_scan_reduction_bytes_per_token':int(206438400-per*30)}
    with open(args.out,'w') as f: json.dump(result,f,indent=2);f.write('\n')
    print(args.out,flush=True)

if __name__=='__main__': main()
