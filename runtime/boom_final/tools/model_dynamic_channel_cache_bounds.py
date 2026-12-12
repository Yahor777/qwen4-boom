#!/usr/bin/env python3
"""Optimistic analytic cache bounds for dynamic channel-granular expert execution."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from parse_moe_cache_trace import parse
from analyze_moe_cache_oracle import events_from_records,layer_cost,simulate

def analyze(trace):
 d=parse(trace);basecost={}
 def bc(key):
  if key not in basecost:basecost[key]=layer_cost(d['groups'],key[0])
  return basecost[key]
 rows=[]
 for topn in [8,4]:
  ev0=events_from_records(d,True);ev=[]
  for i,l,ids in ev0:
   # crude fixed-topN traffic bound: keeps router order as recorded, no quality claim
   ev.append((i,l,ids[:topn]))
  tokens=len(ev)/len({l for _,l,_ in ev}) if ev else 1
  for frac,k in [(1.0,512),(0.5,256),(0.25,128),(0.125,64)]:
   def cost(key,frac=frac):return max(1,int(bc(key)*frac))
   for capmib in [512,1536,2560]:
    r=simulate(ev,cost,capmib*1048576,'belady')
    rows.append({'trace':str(trace),'topn':topn,'effective_channels_per_expert':k,'traffic_fraction_vs_full_expert':frac,'capacity_mib':capmib,'oracle_miss_mb_per_token':r['miss_bytes']/tokens/1e6,'oracle_demand_mb_per_token':r['total_demand_bytes']/tokens/1e6,'byte_hit_rate':r['byte_hit_rate'],'decode_tokens_est':tokens})
 return rows
out=[]
for trace in sys.argv[1:] or ['/home/ubuntu/repos/qwen4-boom/results/boom_final/traces/rx570_cache512_long256_2250.mct']:
 out+=analyze(trace)
res={'schema':'qwen4boom.dynamic-channel-cache-bound.v1','status':'ANALYTIC_OPTIMISTIC_ORACLE_MODEL_NOT_MEASURED_RUNTIME_NOT_QUALITY_PROOF','assumptions':['selected channel cost scales linearly with k/512','cache can store channel-granular units with perfect future knowledge','channel reuse is optimistically assumed equivalent to whole-expert reuse','fixed top4 traffic variant preserves router order and makes no quality claim'],'strict_budget_bytes_per_token_at_100toks':1000000,'results':out}
Path('/home/ubuntu/models/dynamic_channel_cache_bounds.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
