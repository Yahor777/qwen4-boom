import sys,json,subprocess
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from parse_moe_cache_trace import parse
from analyze_moe_cache_oracle import events_from_records, simulate, layer_cost
trace='/tmp/cache_simple_n128.mct'
d=parse(trace);ev=events_from_records(d,True);tokens=len(ev)/40
def cost(key):return layer_cost(d['groups'],key[0])
measured={
 793:{'hit_rate':0.6725013844412876,'misses':13602,'stream_mb_per_output':144.7681209448819},
 1586:{'hit_rate':0.9052319842053307,'misses':3936,'stream_mb_per_output':41.891436850393696},
 2379:{'hit_rate':0.9257457925023476,'misses':3084,'stream_mb_per_output':32.82347338582677},
}
# measured runtime uses include prompt/cold start; sim/oracle rows are decode-only events from the MCT trace
sim_runtime_policy={
 793:{'hit_rate':0.681239,'misses':12957,'miss_mb_per_token':137.87614847},
 1586:{'hit_rate':0.914190,'misses':3488,'miss_mb_per_token':37.11599953},
 2379:{'hit_rate':0.932740,'misses':2734,'miss_mb_per_token':29.09264413},
}
rows=[]
for slots in [793,1586,2379]:
 cap=slots*1351680
 row={'slots':slots,'approx_cache_mib':slots*1351680/1048576,'measured_runtime_n128':measured[slots],'offline_runtime_policy_sim':sim_runtime_policy[slots],'policies':{}}
 for pol in ['lru','lfu','belady']:
  r=simulate(ev,cost,cap,pol)
  row['policies'][pol]={'byte_hit_rate':r['byte_hit_rate'],'miss_mb_per_token':r['miss_bytes']/tokens/1e6,'hits':r['hits'],'misses':r['misses'],'final_keys':r['final_keys']}
 rows.append(row)
out={'schema':'qwen4boom.cache-policy-trace-compare.v1','trace_sha256':'eaaee92e704a74b9c15212971ccd07205a91cc32410319ad0f665ae91cdf9ad8','trace':'cache_simple_n128.mct','workload_stdout':'repetitive incorrect arithmetic string `2+2=5` repeated; extremely cache-friendly, not natural text','decode_tokens_est':tokens,'decode_events':len(ev),'expert_bytes':1351680,'rows':rows,'note':'runtime measurements include prompt/cold-start; simulator/oracle are decode-only offline trace replay. Belady uses future knowledge and is an optimistic bound, not deployable.'}
open('/tmp/cache_simple_trace_policy_compare.json','w').write(json.dumps(out,indent=2)+'\n')
print(json.dumps({'tokens':tokens,'rows':rows},indent=2))
