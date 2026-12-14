#!/usr/bin/env python3
"""Joint optimistic cache+batching bandwidth screen with cross-window retention."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from expert_cache_simulation import object_sizes,build_stream,simulate_lru
from phase2b_cache_lp import fractional_lp,total_bytes,simulate_lfu
ROOT=Path(__file__).resolve().parents[1]

def batch_stream(stream,window_tokens):
    per_token=40*8;per_batch=window_tokens*per_token
    out=[]
    for start in range(0,len(stream),per_batch):
        chunk=stream[start:start+per_batch]
        seen_layer=set()
        # preserve first-use order while collapsing duplicate object use inside a batch/layer
        for x in chunk:
            if x not in seen_layer:
                seen_layer.add(x);out.append(x)
    return out

def eval_case(stream,sizes,cap,label,tokens):
    total=total_bytes(stream,sizes)
    lp=fractional_lp(stream,sizes,cap)
    miss=total-(lp['lp_saved_bytes'] or 0)
    return {'label':label,'stream_events':len(stream),'total_access_mb':total/1e6,'lp_intervals':lp['intervals'],'lp_nonzeros':lp.get('nonzeros'),'lp_solve_time_s':lp.get('solve_time_s'),'lp_hit_byte_upper_bound':(lp['lp_saved_bytes'] or 0)/total if total else 0,'miss_mb_per_token':miss/tokens/1e6,'bandwidth_only_tokens_per_s':100e6/(miss/tokens) if miss else None,'lru_hit_byte_rate':simulate_lru(stream,sizes,cap)['hit_byte_rate'],'lfu_hit_byte_rate':simulate_lfu(stream,sizes,cap)['hit_byte_rate']}

def main():
    t0=time.time();sizes=object_sizes();full,n=build_stream(Path('/home/ubuntu/data/qwen4_activation_dump'))
    out={'trace':'512 teacher-forced WikiText rows from existing activation dump; not real autoregressive generation','model':'objects batched by non-overlapping token windows; duplicate object use inside a window is collapsed; fractional LP allows cross-window retention','warning':'optimistic bandwidth-only screen; perfect acceptance, zero draft/verifier cost, zero latency/IOPS/compute, fractional offline cache','cases':[]}
    for capg in [1.0,4.0]:
        cap=int(capg*(2**30))
        for w in [4,8,32]:
            bs=batch_stream(full,w)
            out['cases'].append(eval_case(bs,sizes,cap,f'cold_unique_batch{w}_cap{capg}gib',n))
            print('done',capg,w,flush=True)
    # repeated workload sanity case: two passes over the same unique 512-token trace, batch32.
    # This is explicitly replay/repeated-workload evidence, not new generation.
    bs=batch_stream(full,32);double=bs+bs
    for capg in [1.0,4.0]:
        cap=int(capg*(2**30));r=eval_case(double,sizes,cap,f'repeated_workload_two_pass_batch32_cap{capg}gib',2*n);r['not_new_generation']=True;out['cases'].append(r)
    out['wall_time_s']=time.time()-t0
    path=ROOT/'results'/'phase2c'/'joint_bandwidth.json';path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'out':str(path),'wall_time_s':out['wall_time_s']},indent=2))
if __name__=='__main__':main()
