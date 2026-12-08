#!/usr/bin/env python3
"""GGUF checkpoint inventory and byte accounting for Agent 4."""
import csv,json,sys,hashlib,os
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
ROOT=Path(__file__).resolve().parents[2]
CORE=Path('/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')
PLE=Path('/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf')

def scalar(field):
    p=field.parts[-1]
    try:
        if hasattr(p,'tobytes') and field.types[-1].name=='STRING':return p.tobytes().decode('utf-8','replace')
        return p.tolist() if getattr(p,'size',1)>1 else p.item()
    except Exception:return str(p)

def cat(name):
    if any(k in name for k in ['ffn_gate_exps','ffn_up_exps','ffn_down_exps']):return 'routed_experts'
    if 'ffn_gate_inp' in name:return 'router'
    if 'shexp' in name:return 'shared_expert'
    if 'token_embd' in name:return 'token_embeddings'
    if name.startswith('output.weight'):return 'output_head'
    if 'output_hc' in name:return 'hyper_connection_output'
    if 'nextn' in name or 'hc_' in name:return 'mtp_or_hyper_connection_aux'
    if 'indexer' in name:return 'attention_indexer'
    if 'attn' in name or 'attention' in name:return 'attention'
    if 'ple' in name or 'ngram' in name:return 'ple_runtime'
    if 'norm' in name:return 'normalization'
    return 'other'

def main():
    outdir=ROOT/'results'/'parallel'/'agent4';outdir.mkdir(parents=True,exist_ok=True)
    reader=GGUFReader(str(CORE))
    rows=[];groups=defaultdict(lambda:{'tensors':0,'elements':0,'bytes':0})
    types=defaultdict(lambda:{'tensors':0,'elements':0,'bytes':0})
    for t in reader.tensors:
        c=cat(t.name);typ=str(t.tensor_type).replace('GGMLQuantizationType.','')
        row={'name':t.name,'category':c,'shape':'x'.join(map(str,t.shape)),'elements':int(t.n_elements),'bytes':int(t.n_bytes),'type':typ,'data_offset':int(t.data_offset)}
        rows.append(row)
        for g in [groups[c],types[typ]]:g['tensors']+=1;g['elements']+=row['elements'];g['bytes']+=row['bytes']
    with (outdir/'gguf_tensor_inventory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=['general.architecture','qwen4exp.context_length','qwen4exp.embedding_length','qwen4exp.expert_count','qwen4exp.expert_used_count','qwen4exp.expert_feed_forward_length','qwen4exp.expert_shared_feed_forward_length','qwen4exp.attention.head_count','qwen4exp.attention.head_count_kv','qwen4exp.ple.layers','qwen4exp.ple.ngram_size','qwen4exp.ple.heads_per_ngram','qwen4exp.full_attention_interval','qwen4exp.hyper_connection.count']
    meta={k:scalar(reader.fields[k]) for k in keys if k in reader.fields}
    summary={'core_path':str(CORE),'core_file_bytes':CORE.stat().st_size,'ple_path':str(PLE),'ple_file_bytes':PLE.stat().st_size,'tensor_count':len(rows),'tensor_payload_bytes':sum(r['bytes'] for r in rows),'metadata':meta,'by_category':dict(sorted(groups.items())),'by_type':dict(sorted(types.items())),'unclassified':[r['name'] for r in rows if r['category']=='other']}
    (outdir/'checkpoint_inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'tensors':len(rows),'payload_gb':summary['tensor_payload_bytes']/1e9,'categories':{k:round(v['bytes']/1e9,3) for k,v in groups.items()}},indent=2))
if __name__=='__main__':main()
