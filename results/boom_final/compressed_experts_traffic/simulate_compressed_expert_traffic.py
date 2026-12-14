import sys,json,collections,time
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from parse_moe_cache_trace import parse
from simulate_moe_cache_policy import class_lru, simple_lru

def decode_records(trace):
    return [r for r in trace['records'] if r['n_ids']==trace['n_expert_used']]

def trunc_records(records,km):
    return [{'layer':r['layer'],'n_used':km,'n_ids':km,'ids':r['ids'][:km]} for r in records]

def eval_trace(path):
    tr=parse(path); recs=decode_records(tr); tokens=len(recs)/tr['n_layers']
    nexp=tr['groups'][0]['n_expert']; nl=tr['n_layers']; eb=1351680
    out={'trace':str(path),'decode_records':len(recs),'decode_token_estimate':tokens,'arms':{}}
    for km in [8,4,2,1]:
        rr=trunc_records(recs,km) if km<8 else recs
        arms=[]
        for gib in [1,2,3,4,5]:
            cap=int((gib*1024**3)//eb)
            res=class_lru(rr,nl,nexp,cap,eb,128.0)
            arms.append({'capacity_gib':gib,'slots':cap,'miss_mb_per_token':res['miss_bytes']/tokens/1e6,'hit_rate':res['hits']/(res['hits']+res['misses']),'misses':res['misses'],'hits':res['hits']})
        out['arms'][str(km)]=arms
    return out
paths=list(Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/routing_traces_t4').glob('*.mct'))+list(Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/windows_streaming_rx570_20261212').glob('*.mct'))
rows=[]
for p in sorted(paths):
    try: rows.append(eval_trace(p))
    except Exception as e: rows.append({'trace':str(p),'error':repr(e)})
res={'schema':'qwen4boom.compressed-experts-first-order-traffic.v1','status':'FIRST_ORDER_ID_ONLY_CACHE_REPLAY_NOT_QUALITY_OR_SPEED_PROOF','created_epoch':time.time(),'assumptions':['MCT1 expert id order is routing-priority order; only decode records n_ids==8 used','compressed-expert arm requires full reads only for first km experts per token; auxiliary experts are replaced by tiny vectors','routing sequence unchanged even though hidden-state modulation would alter computation; this is a ceiling/boundary not exact prediction','expert pair bytes 1351680; ClassLRU half-life128 replay'], 'results':rows}
out='/tmp/compressed_experts_traffic.json'
open(out,'w').write(json.dumps(res,indent=2)+'\n')
print(out)
for r in rows:
 print('\n',Path(r['trace']).name, 'tokens',round(r.get('decode_token_estimate',0),1), r.get('error',''))
 if 'arms' in r:
  for gib in [1,2,3,4,5]:
   vals=[]
   for km in [8,4,2,1]:
    a=next(x for x in r['arms'][str(km)] if x['capacity_gib']==gib)
    vals.append(f"k{km}:{a['miss_mb_per_token']:.1f}")
   print(gib,' '.join(vals))
