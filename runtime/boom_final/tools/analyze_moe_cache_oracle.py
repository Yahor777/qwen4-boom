#!/usr/bin/env python3
"""Byte-weighted MoE routing/cache oracle analysis for MCT1 traces.

Belady/MIN is an offline oracle with future knowledge: an optimistic diagnostic bound,
not a deployable cache policy.
"""
from __future__ import annotations
import argparse, bisect, collections, csv, heapq, json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from parse_moe_cache_trace import parse

def layer_cost(groups, layer):
    for g in groups:
        if layer in g['layers']:
            return int(sum(g['expert_component_bytes']))
    raise KeyError(layer)

def events_from_records(d, decode_only=True, topk=None):
    ev=[]; token_marks=[]
    for ri,r in enumerate(d['records']):
        if decode_only and r['n_ids'] != d['n_expert_used']:
            continue
        # one cache demand per distinct expert in this layer/lookup; repeated ids are batch/token reuse
        ids=list(dict.fromkeys(r['ids']))
        if topk is not None:
            ids=ids[:topk]
        ev.append((ri,r['layer'],ids))
        token_marks.append(ri)
    return ev

def simulate(ev, cost, capacity, policy):
    cache={}  # key -> metadata
    cache_bytes=0
    hits=misses=hitbytes=missbytes=0
    totalbytes=0
    positions=collections.defaultdict(list)
    if policy=='belady':
        for i,(_,layer,ids) in enumerate(ev):
            for e in ids: positions[(layer,e)].append(i)

    heap=[]
    versions=collections.defaultdict(int)

    def nextuse(key,i):
        arr=positions[key]
        j=bisect.bisect_right(arr,i)
        return arr[j] if j<len(arr) else 10**18

    def priority(key,ent,i):
        if policy=='lru': return (ent['last'],key)
        if policy=='lfu': return (ent['uses'],ent['last'],key)
        if policy=='belady': return (-nextuse(key,i),key)
        raise ValueError(policy)

    def touch(key,i):
        ent=cache[key]
        versions[key]+=1
        heapq.heappush(heap,(priority(key,ent,i),versions[key],key))

    def evict_one():
        while heap:
            _,ver,key=heapq.heappop(heap)
            if key in cache and ver==versions[key]:
                return key
        raise RuntimeError('eviction heap is empty while cache is not empty')

    def admit(key,costbytes,i):
        nonlocal cache_bytes
        if costbytes>capacity:return
        while cache_bytes+costbytes>capacity and cache:
            victim=evict_one()
            old=cache.pop(victim)
            cache_bytes-=old['cost']
        if cache_bytes+costbytes<=capacity:
            cache[key]={'cost':costbytes,'last':i,'uses':0}
            cache_bytes+=costbytes

    for i,(_,layer,ids) in enumerate(ev):
        for e in ids:
            key=(layer,e);c=cost(key)
            totalbytes+=c
            ent=cache.get(key)
            if ent is not None:
                hits+=1;hitbytes+=c;ent['uses']+=1;ent['last']=i
            else:
                misses+=1;missbytes+=c
                admit(key,c,i)
                if key in cache: cache[key]['uses']+=1;cache[key]['last']=i
            if key in cache: touch(key,i)
    return {'hits':hits,'misses':misses,'hit_bytes':hitbytes,'miss_bytes':missbytes,'total_demand_bytes':totalbytes,'byte_hit_rate':hitbytes/totalbytes if totalbytes else 0,'final_resident_bytes':sum(v['cost'] for v in cache.values()),'final_keys':len(cache)}

def analyze(trace, topk=None):
    d=parse(trace)
    cost_cache={}
    def cost(key): 
        if key not in cost_cache:cost_cache[key]=layer_cost(d['groups'],key[0])
        return cost_cache[key]
    ev=events_from_records(d,True,topk)
    decode_tokens=len(ev)/len({l for _,l,_ in ev}) if ev else 0
    # exact denominator should be all MoE layers present in trace
    layers=sorted({l for _,l,_ in ev})
    if layers: decode_tokens=len(ev)/len(layers)
    capacities=[256*1048576,512*1048576,1024*1048576,1536*1048576]
    rows=[]
    for cap in capacities:
        for policy in ['lru','lfu','belady']:
            r=simulate(ev,cost,cap,policy)
            r.update({'trace':str(trace),'topk':topk or d['n_expert_used'],'policy':policy,'capacity_bytes':cap,'capacity_mib':cap/1048576,'decode_events':len(ev),'decode_tokens_est':decode_tokens,'miss_bytes_per_token':r['miss_bytes']/decode_tokens if decode_tokens else 0,'demand_bytes_per_token':r['total_demand_bytes']/decode_tokens if decode_tokens else 0})
            rows.append(r)
    return rows,{'trace':str(trace),'topk':topk or d['n_expert_used'],'records':len(d['records']),'truncated_records':d.get('truncated_records',0),'trailing_bytes':d.get('trailing_bytes',0),'decode_records':len(ev),'layers':layers,'decode_tokens_est':decode_tokens,'expert_component_bytes_by_layer':{str(l):cost((l,0)) for l in layers}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('traces',nargs='+');ap.add_argument('--out-prefix',required=True);ap.add_argument('--topk',type=int,default=None,help='truncate ordered decode expert ids to top-k; valid because ggml_argsort_top_k is descending');args=ap.parse_args()
    allrows=[];meta=[]
    for t in args.traces:
        rows,m=analyze(t,args.topk);allrows+=rows;meta.append(m)
    out=Path(args.out_prefix);out.parent.mkdir(parents=True,exist_ok=True)
    fields=['trace','topk','policy','capacity_mib','decode_tokens_est','decode_events','hits','misses','hit_bytes','miss_bytes','total_demand_bytes','byte_hit_rate','miss_bytes_per_token','demand_bytes_per_token','final_resident_bytes','final_keys']
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r.get(k) for k in fields} for r in allrows])
    best=[]
    for cap in sorted({r['capacity_mib'] for r in allrows}):
        xs=[r for r in allrows if r['capacity_mib']==cap and r['policy']=='belady']
        if xs:
            best.append({'capacity_mib':cap,'min_oracle_miss_bytes_per_token':min(x['miss_bytes_per_token'] for x in xs),'max_oracle_miss_bytes_per_token':max(x['miss_bytes_per_token'] for x in xs),'mean_oracle_miss_bytes_per_token':sum(x['miss_bytes_per_token'] for x in xs)/len(xs)})
    summary={'schema':'qwen4boom.final.moe-cache-oracle.v1','status':'MEASURED_TRACE_ORACLE_OFFLINE_OPTIMISTIC_NOT_DEPLOYABLE','traces':meta,'results':allrows,'belady_by_capacity':best,'strict_ssd_budget_interpretation':{'ssd_cap_bytes_per_second':100000000,'target_tokens_per_second':100,'allowed_physical_read_bytes_per_token':1000000,'routed_expert_only_note':'this excludes PLE/backbone/attention/KV/output/runtime traffic'},'verdict':'FAIL_ORACLE_far_above_1MB_per_token' if best and min(x['min_oracle_miss_bytes_per_token'] for x in best)>1000000 else 'INCONCLUSIVE'}
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'rows':len(allrows),'belady_by_capacity':best,'verdict':summary['verdict'],'out':str(out)},indent=2))
if __name__=='__main__':raise SystemExit(main())
