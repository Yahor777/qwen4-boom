#!/usr/bin/env python3
"""Parse llama.cpp LLAMA_MOE_CACHE_TRACE (MCT1) into routing/cache evidence."""
from __future__ import annotations
import argparse, collections, csv, json, struct
from pathlib import Path

def u32(buf,off): return struct.unpack_from('<I',buf,off)[0],off+4
def i32(buf,off): return struct.unpack_from('<i',buf,off)[0],off+4
def u64(buf,off): return struct.unpack_from('<Q',buf,off)[0],off+8
def f64(buf,off): return struct.unpack_from('<d',buf,off)[0],off+8

def parse(path):
    buf=Path(path).read_bytes()
    if buf[:4]!=b'MCT1': raise ValueError('not an MCT1 trace')
    off=4
    n_layers,off=u32(buf,off); n_used,off=u32(buf,off); n_groups,off=u32(buf,off)
    groups=[]
    for _ in range(n_groups):
        gid,off=u32(buf,off); n_expert,off=u32(buf,off); n_glayers,off=u32(buf,off)
        layer_ids=[]
        for _ in range(n_glayers): x,off=u32(buf,off);layer_ids.append(x)
        split,off=f64(buf,off); split_sum,off=f64(buf,off)
        host_bytes,off=u64(buf,off); dev_host_bytes,off=u64(buf,off); align,off=u64(buf,off)
        n_ref,off=u32(buf,off)
        expert_bytes=[]
        for _ in range(n_ref): x,off=u64(buf,off);expert_bytes.append(x)
        groups.append({'id':gid,'n_expert':n_expert,'layers':layer_ids,'host_bytes':host_bytes,'device_host_bytes':dev_host_bytes,'expert_component_bytes':expert_bytes})
    records=[]
    truncated_records=0
    while off+12<=len(buf):
        il,off=i32(buf,off); nu,off=i32(buf,off); n,off=i32(buf,off)
        if n<0 or off+4*n>len(buf):
            truncated_records+=1
            off-=12
            break
        ids=list(struct.unpack_from('<'+'i'*n,buf,off));off+=4*n
        records.append({'layer':il,'n_used':nu,'n_ids':n,'ids':ids})
    return {'n_layers':n_layers,'n_expert_used':n_used,'groups':groups,'records':records,'trailing_bytes':len(buf)-off,'truncated_records':truncated_records}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--out-prefix',required=True)
    args=ap.parse_args()
    d=parse(args.trace)
    counts=collections.Counter(); rec_counts=[]
    total_uses=0; unique_pairs=set()
    for r in d['records']:
        c=collections.Counter(r['ids'])
        total_uses+=len(r['ids'])
        unique_pairs.update((r['layer'],e) for e in c)
        for e,n in c.items(): counts[(r['layer'],e)]+=n
        rec_counts.append({'layer':r['layer'],'n_ids':r['n_ids'],'unique_experts':len(c),'uses':len(r['ids'])})
    rows=[]
    for (layer,e),n in counts.most_common():
        rows.append({'layer':layer,'expert':e,'uses':n,'share_of_all_uses':n/total_uses if total_uses else 0})
    # Cumulative coverage if a hypothetical perfect frequency cache keeps the hottest global layer-expert pairs.
    ordered=[n for _,n in counts.most_common()]
    cumulative=[];acc=0
    for n in ordered:
        acc+=n;cumulative.append(acc)
    total=acc or 1
    coverage={}
    for slots in [64,128,256,512,1024,2048,4096,10240]:
        i=min(slots,len(cumulative))-1
        coverage[str(slots)]=cumulative[i]/total if i>=0 else 0
    out=Path(args.out_prefix);out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['layer','expert','uses','share_of_all_uses']);w.writeheader();w.writerows(rows)
    summary={'schema':'qwen4boom.final.moe-cache-trace-summary.v1','status':'MEASURED_ROUTING_FREQUENCY_NOT_EXACT_CACHE_HIT_RATE','records':len(d['records']),'truncated_records':d.get('truncated_records',0),'trailing_bytes':d.get('trailing_bytes',0),'expert_uses':total_uses,'unique_layer_expert_pairs_used':len(unique_pairs),'n_expert_used_per_token_per_layer':d['n_expert_used'],'perfect_frequency_cache_coverage_by_global_slots':coverage,'groups':d['groups'],'trace':str(args.trace),'note':'Exact runtime hit rates come from llama.cpp shutdown logs; this table measures routing skew independent of cache policy.'}
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'records':len(d['records']),'uses':total_uses,'unique_pairs':len(unique_pairs),'coverage':coverage,'out':str(out)},indent=2))
if __name__=='__main__':raise SystemExit(main())
