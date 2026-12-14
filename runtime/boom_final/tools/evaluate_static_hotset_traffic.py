#!/usr/bin/env python3
"""Evaluate train-frequency static MoE hotsets on an independent MCT1 runtime trace."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from parse_moe_cache_trace import parse

def load_capture_freq(dump,layer):
    dump=Path(dump)
    chunks=sorted(dump.glob(f'blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv'),key=lambda p:int(p.stem.rsplit('chunk',1)[1]))
    ids=[]
    for cp in chunks:
        ne0,ne1,nb0,nb1=map(int,cp.read_text().splitlines()[1].split(','))
        raw=np.fromfile(cp.with_suffix('.bin'),dtype=np.uint8)
        arr=np.empty((ne1,ne0),dtype=np.int32)
        for row in range(ne1):
            base=row*nb1
            arr[row]=np.frombuffer(raw[base:base+ne0*nb0],dtype=np.uint8).view(np.int32)[:ne0]
        ids.append(arr)
    if not ids: raise FileNotFoundError(f'no id chunks for layer {layer}')
    arr=np.concatenate(ids,axis=0)
    return np.bincount(arr.reshape(-1),minlength=256).astype(np.int64)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('trace');ap.add_argument('capture_dump');ap.add_argument('--out',required=True)
    args=ap.parse_args()
    d=parse(args.trace)
    layers=sorted({r['layer'] for r in d['records'] if r['n_ids']==d['n_expert_used']})
    freq={l:load_capture_freq(args.capture_dump,l) for l in layers}
    events=[]
    for r in d['records']:
        if r['n_ids']!=d['n_expert_used']: continue
        events.append((r['layer'],list(dict.fromkeys(r['ids']))))
    tokens=len(events)/len(layers) if layers else 0
    cost=float(sum(d['groups'][0]['expert_component_bytes'])) if d['groups'] else 1.0
    rows=[]
    for k in [16,32,48,64,80,96,128,160,192,224,256]:
        hot={l:set(np.argsort(freq[l])[-k:].tolist()) for l in layers}
        hits=misses=0
        for l,ids in events:
            for e in ids:
                if e in hot[l]:hits+=1
                else:misses+=1
        total=hits+misses
        rows.append({'policy':'per_layer_topk_train_frequency','k_per_layer':k,'slots_total':k*len(layers),'hit_rate':hits/total if total else 0,'miss_bytes_per_token':misses*cost/tokens if tokens else 0,'demand_bytes_per_token':total*cost/tokens if tokens else 0,'resident_expert_bytes_q3':k*len(layers)*cost})
    # Global hottest layer-expert pairs, using the same train capture. This matches the global-slot nature of the runtime cache better than equal-k.
    pairfreq=[]
    for l,c in freq.items():
        for e,n in enumerate(c):pairfreq.append((int(n),l,e))
    pairfreq.sort(reverse=True)
    for slots in [1024,2048,4096,6144,10240]:
        hot=set()
        for n,l,e in pairfreq[:slots]:hot.add((l,e))
        hits=misses=0
        for l,ids in events:
            for e in ids:
                if (l,e) in hot:hits+=1
                else:misses+=1
        total=hits+misses
        rows.append({'policy':'global_top_layer_expert_train_frequency','slots_total':slots,'hit_rate':hits/total if total else 0,'miss_bytes_per_token':misses*cost/tokens if tokens else 0,'demand_bytes_per_token':total*cost/tokens if tokens else 0,'resident_expert_bytes_q3':slots*cost})
    out={'schema':'qwen4boom.static-hotset-traffic.v1','status':'TRAIN_FREQUENCY_GENERALIZATION_DIAGNOSTIC_NOT_QUALITY_PROOF','trace':str(args.trace),'capture_dump':str(args.capture_dump),'capture_warning':'activation_capture_c4 frequency provenance is treated as BF16 teacher capture but the directory lacks self-contained model/checkpoint metadata','decode_tokens_est':tokens,'layers':layers,'expert_component_bytes':cost,'strict_budget_bytes_per_token':1000000,'rows':rows}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'decode_tokens_est':tokens,'best':min(rows,key=lambda r:r['miss_bytes_per_token']),'out':args.out},indent=2))
if __name__=='__main__':main()
