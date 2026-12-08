#!/usr/bin/env python3
"""Scalable byte-exact cache/traffic estimates for batched routed-expert streams."""
import json,sys
from collections import OrderedDict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from expert_cache_simulation import build_stream,object_sizes
ROOT=Path(__file__).resolve().parents[1]

def batch_events(stream,tokens_per_batch):
    per_token=40*8;per_batch=tokens_per_batch*per_token
    for start in range(0,len(stream),per_batch):
        chunk=stream[start:start+per_batch]
        seen=set();out=[]
        for x in chunk:
            if x not in seen:seen.add(x);out.append(x)
        yield out

def lru_pass(events,sizes,capacity,state=None):
    cache=state if state is not None else OrderedDict()
    used=sum(cache.values());hitb=missb=0
    for x in events:
        sz=sizes[x]
        if x in cache:
            hitb+=sz;cache.move_to_end(x)
        else:
            missb+=sz;cache[x]=sz;used+=sz
            while used>capacity and cache:
                _,os=cache.popitem(last=False);used-=os
    return hitb,missb,cache

def eval_batch(full,sizes,n,batch_tokens,capacity):
    windows=list(batch_events(full,batch_tokens));flat=[x for w in windows for x in w]
    ideal_bytes=sum(sizes[x] for x in flat)
    cold_bytes=sum(sum(sizes[x] for x in w) for w in windows) # same as ideal for one pass, explicit cold windows
    hitb,missb,cache=lru_pass(flat,sizes,capacity)
    hit2,miss2,cache2=lru_pass(flat,sizes,capacity,cache.copy())
    return {
        'batch_tokens':batch_tokens,'events':len(flat),'ideal_dedup_mb_per_token':ideal_bytes/n/1e6,
        'no_cross_window_cold_mb_per_token':cold_bytes/n/1e6,
        'cross_window_lru_first_pass_miss_mb_per_token':missb/n/1e6,
        'cross_window_lru_first_pass_hit_byte_rate':hitb/(hitb+missb),
        'cross_window_lru_second_pass_miss_mb_per_token':miss2/n/1e6,
        'cross_window_lru_second_pass_hit_byte_rate':hit2/(hit2+miss2),
        'first_pass_bw_ceiling_tokens_per_s':100e6/(missb/n),
        'second_pass_bw_ceiling_tokens_per_s':100e6/(miss2/n) if miss2 else None,
        'final_cache_bytes':sum(cache.values()),'final_cache_objects':len(cache),
    }

def main():
    full,n=build_stream(Path('/home/ubuntu/data/qwen4_activation_dump'));sizes=object_sizes()
    first={};seen=set();fb=0
    for x in full:
        if x not in seen:seen.add(x);fb+=sizes[x]
    first={'distinct_bytes':sum(sizes[x] for x in seen),'first_use_mb_per_token':fb/n/1e6,'first_use_bw_ceiling_tokens_per_s':100e6/(fb/n)}
    cases={}
    for capg in [1.0,4.0]:
        cap=int(capg*2**30)
        cases[f'{capg}GiB']={str(w):eval_batch(full,sizes,n,w,cap) for w in [1,4,8,16,32]}
    out={'method':'byte-exact object sizes; within-batch duplicate reads coalesced idealistically; LRU is a realistic online policy, not optimal; first pass includes cold start; second pass is repeated cached replay and not new generation','tokens':n,'object_bytes_total':sum(sizes.values()),'first_use_lower_bound':first,'cases':cases}
    path=ROOT/'results'/'phase2c'/'bandwidth_scalable.json';path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'tokens':n,'first_use':first},indent=2))
if __name__=='__main__':main()
