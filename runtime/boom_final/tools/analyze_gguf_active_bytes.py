#!/usr/bin/env python3
"""Estimate per-token active weight bytes for qwen4exp GGUF artifacts.

This is a static execution-layout estimate: dense/output/shared-expert weights are
counted fully per token; routed experts are scaled by expert_used_count/expert_count.
Embedding/PLE sparse row lookups are reported separately as resident footprint, not
as full per-token reads.
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
import gguf

LAYER_RE = re.compile(r'^blk\.(\d+)\.(.+)$')

def field_value(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None: return default
    try:
        if len(f.types) > 1 and str(f.types[0]).endswith('ARRAY'):
            return [int(x[0]) for x in f.parts[5:]]
        if len(f.parts) >= 4:
            return int(f.parts[-1][0])
    except Exception:
        pass
    return default

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--json-out')
    args=ap.parse_args()
    r=gguf.GGUFReader(args.model)
    n_exp=int(field_value(r,'qwen4exp.expert_count',256))
    n_used_raw=field_value(r,'qwen4exp.expert_used_count',8)
    n_used=n_used_raw
    cats={}
    layers={}
    for t in r.tensors:
        name=t.name; size=int(t.n_bytes); typ=str(t.tensor_type).split('.')[-1]
        m=LAYER_RE.match(name)
        layer=int(m.group(1)) if m else -1
        base=m.group(2) if m else name
        if any(x in base for x in ('ffn_gate_up_exps','ffn_down_exps','ffn_gate_exps','ffn_up_exps')):
            cat='routed_experts_resident'
            if isinstance(n_used_raw,list) and 0 <= layer < len(n_used_raw):
                n_used_layer=n_used_raw[layer]
            elif isinstance(n_used_raw,int):
                n_used_layer=n_used_raw
            else:
                n_used_layer=8
            active=size*n_used_layer/n_exp
            active_cat='routed_experts_active_topk'
        elif base.startswith(('ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp')):
            cat='shared_expert'; active=size; active_cat=cat
        elif base.startswith(('attn_','ssm_','hc_','indexer.')) or base in ('attn_norm.weight','ffn_norm.weight'):
            cat='layer_dense'; active=size; active_cat=cat
        elif base.startswith('ple_'):
            cat='layer_ple_resident'; active=0; active_cat=None
        elif layer >= 0:
            cat='layer_other'; active=size; active_cat=cat
        elif name == 'output.weight':
            cat='output'; active=size; active_cat=cat
        elif 'embd' in name:
            cat='embedding_resident'; active=0; active_cat=None
        else:
            cat='global_other'; active=size; active_cat=cat
        d=cats.setdefault(cat,{'resident_bytes':0,'active_bytes_per_token':0.0,'tensors':0,'types':{}})
        d['resident_bytes']+=size; d['tensors']+=1; d['types'][typ]=d['types'].get(typ,0)+1
        if active_cat:
            cats.setdefault(active_cat,{'resident_bytes':0,'active_bytes_per_token':0.0,'tensors':0,'types':{}})
            d['active_bytes_per_token']+=active
        ld=layers.setdefault(layer,{'resident_bytes':0,'routed_resident_bytes':0,'routed_active_bytes_per_token':0.0,'dense_active_bytes_per_token':0.0})
        ld['resident_bytes']+=size
        if cat=='routed_experts_resident':
            ld['routed_resident_bytes']+=size; ld['routed_active_bytes_per_token']+=active
        elif active:
            ld['dense_active_bytes_per_token']+=active
    active_total=sum(v['active_bytes_per_token'] for v in cats.values())
    layer_rows=[]
    for layer in sorted(k for k in layers if k>=0):
        v=layers[layer]
        layer_rows.append({'layer':layer,**{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()},'active_total_bytes_per_token':round(v['routed_active_bytes_per_token']+v['dense_active_bytes_per_token'],3)})
    out={
      'schema':'qwen4boom.active-bytes-estimate.v1',
      'model':args.model,
      'expert_count':n_exp,
      'expert_used_count':n_used,
      'active_weight_bytes_per_token':round(active_total,3),
      'active_weight_mib_per_token':round(active_total/1048576,3),
      'categories':cats,
      'layers':layer_rows,
      'notes':[
        'routed expert bytes scaled linearly by expert_used_count/expert_count',
        'embedding and PLE tables are resident/sparse-read footprints and are not counted as full per-token reads',
        'KV cache, activations, dequantization scratch and runtime workspaces are excluded'
      ]
    }
    s=json.dumps(out,indent=2)
    if args.json_out: Path(args.json_out).write_text(s+'\n')
    print(json.dumps({k:out[k] for k in ('active_weight_bytes_per_token','active_weight_mib_per_token','expert_count','expert_used_count')},indent=2))
if __name__=='__main__': main()
