#!/usr/bin/env python3
"""Measure unique routed-expert bytes for adjacent-token block proxies in real MCT traces."""
import json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[3]/'runtime/boom_final/tools'))
from parse_moe_cache_trace import parse

EXPERT_BYTES=1351680
WIDTH_SCENARIOS={
 'full_width512':1.0,
 'manifest_mean_width_scaled':0.82,
 'uniform_tail320_lower_bound':320/512,
}

def decode_blocks(records):
    blocks=[];i=0
    while i+39<len(records):
        chunk=records[i:i+40]
        if [r['layer'] for r in chunk]==list(range(40)) and all(r['n_ids']==8 for r in chunk):
            blocks.append(chunk);i+=40
        else:i+=1
    return blocks

def analyze(path):
    d=parse(path);blocks=decode_blocks(d['records'])
    out={'file':str(path),'decode_token_blocks':len(blocks),'expert_bytes':EXPERT_BYTES,'batch':{}}
    for b in (1,2,4,8,16):
        scans=[]
        for start in range(0,len(blocks)-b+1,b):
            layers=[]
            for layer in range(40):
                union=set()
                per=[]
                for k in range(b):
                    ids=blocks[start+k][layer]['ids']
                    per.append(len(set(ids)));union.update(ids)
                layers.append({'unique':len(union),'mean_unique_single':sum(per)/len(per)})
            ub=sum(x['unique'] for x in layers)*EXPERT_BYTES
            scans.append({'unique_experts':sum(x['unique'] for x in layers),'unique_bytes':ub,'mean_unique_per_layer':sum(x['unique'] for x in layers)/40})
        vals=[x['unique_bytes'] for x in scans]
        out['batch'][str(b)]={
            'scans':len(vals),'mean_unique_bytes_per_scan':statistics.mean(vals) if vals else 0,
            'p50_unique_bytes_per_scan':statistics.median(vals) if vals else 0,
            'mean_unique_experts_per_scan':statistics.mean([x['unique_experts'] for x in scans]) if scans else 0,
            'mean_unique_experts_per_layer':statistics.mean([x['mean_unique_per_layer'] for x in scans]) if scans else 0,
            'ideal_bytes_per_output_if_all_rows_accepted':statistics.mean(vals)/b if vals else 0,
            'width_scaled_bytes_per_scan':{k:statistics.mean(vals)*v if vals else 0 for k,v in WIDTH_SCENARIOS.items()},
        }
    return out

def main():
    root=Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/routing_traces_t4')
    files=[root/'held_math.mct',root/'held_code.mct',root/'held_multilingual.mct']
    traces=[analyze(x) for x in files]
    agg={'schema':'natural_route_blocks_v1','expert_bytes':EXPERT_BYTES,'width_scenarios':WIDTH_SCENARIOS,'traces':traces,'aggregate':{}}
    for b in (1,2,4,8,16):
        vals=[];ue=[]
        for t in traces:
            vals.append(t['batch'][str(b)]['mean_unique_bytes_per_scan']);ue.append(t['batch'][str(b)]['mean_unique_experts_per_scan'])
        agg['aggregate'][str(b)]={'mean_unique_bytes_per_scan':statistics.mean(vals),'mean_unique_experts_per_scan':statistics.mean(ue),'ideal_bytes_per_output_if_all_rows_accepted':statistics.mean(vals)/b}
    print(json.dumps(agg,indent=2))
if __name__=='__main__':main()
