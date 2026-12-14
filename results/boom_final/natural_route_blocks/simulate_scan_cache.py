#!/usr/bin/env python3
"""Scan-aware whole-expert cache bounds for adjacent natural-token block proxies."""
import json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[3]/'runtime/boom_final/tools'))
from parse_moe_cache_trace import parse
from analyze_natural_route_blocks import decode_blocks,EXPERT_BYTES

def scan_sets(blocks,b):
    scans=[]
    for start in range(0,len(blocks)-b+1,b):
        s=set()
        for layer in range(40):
            for k in range(b):
                for e in set(blocks[start+k][layer]['ids']):s.add(layer*256+e)
        scans.append(s)
    return scans

def lru(scans,cap):
    cache=[];inside=set();miss=0;demand=0
    for s in scans:
        demand+=len(s)
        for k in sorted(s):
            if k in inside:
                cache.remove(k);cache.append(k)
            else:
                miss+=1
                if len(cache)>=cap:
                    old=cache.pop(0);inside.remove(old)
                cache.append(k);inside.add(k)
    return demand,miss

def belady(scans,cap):
    # next-use table over scan indices; uniform-size units
    keys=set().union(*scans) if scans else set();positions={k:[] for k in keys}
    for i,s in enumerate(scans):
        for k in s:positions[k].append(i)
    ptr={k:0 for k in keys};cache=set();miss=0;demand=0
    for i,s in enumerate(scans):
        demand+=len(s)
        for k in s:ptr[k]+=1
        need=s-cache
        miss+=len(need)
        # all rows in the scan have been used once it completes; enforce capacity on the
        # post-scan resident set, keeping entries whose next use is nearest
        for k in need:cache.add(k)
        if len(cache)>cap:
            def nextuse(x):
                p=positions[x];j=ptr[x]
                return p[j] if j<len(p) else 10**9
            cache=set(sorted(cache,key=nextuse)[:cap])
    return demand,miss

def main():
    root=Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/routing_traces_t4')
    files=[root/'held_math.mct',root/'held_code.mct',root/'held_multilingual.mct']
    out={'schema':'scan_aware_whole_expert_cache_bounds_v1','expert_bytes':EXPERT_BYTES,'note':'adjacent-token proxy; oracle Belady future knowledge; ideal per-output division assumes all rows accepted','results':[]}
    for f in files:
        blocks=decode_blocks(parse(f)['records'])
        for b in (1,2,4,8,16):
            scans=scan_sets(blocks,b)
            row={'trace':f.name,'batch_rows':b,'scans':len(scans),'capacities':{}}
            for gib in (1,2):
                cap=int(gib*(1024**3)//EXPERT_BYTES)
                dd={}
                for name,fn in [('lru',lru),('belady',belady)]:
                    demand,miss=fn(scans,cap)
                    dd[name]={'capacity_experts':cap,'demand_mb_per_scan':demand*EXPERT_BYTES/len(scans)/1e6,'miss_mb_per_scan':miss*EXPERT_BYTES/len(scans)/1e6,'miss_mb_per_ideal_output':miss*EXPERT_BYTES/len(scans)/b/1e6,'byte_hit_rate':1-miss/demand}
                row['capacities'][str(gib)+'gib']=dd
            out['results'].append(row)
    agg={}
    for b in (1,2,4,8,16):
        rows=[r for r in out['results'] if r['batch_rows']==b];agg[str(b)]={}
        for g in ('1gib','2gib'):
            agg[str(b)][g]={pol:{'miss_mb_per_ideal_output':statistics.mean(r['capacities'][g][pol]['miss_mb_per_ideal_output'] for r in rows),'byte_hit_rate':statistics.mean(r['capacities'][g][pol]['byte_hit_rate'] for r in rows)} for pol in ('lru','belady')}
    out['aggregate']=agg
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
