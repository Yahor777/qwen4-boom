#!/usr/bin/env python3
import sys,json,glob,os,time
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from export_capture_npz import iter_qcap
base='/home/ubuntu/repos/qwen4-boom/results/boom_final/indexer_temporal_b65086'
rows=[]
for path in sorted(glob.glob(base+'/capture_ctx8192/indexer_top_k-*.qcap'), key=lambda p:int(p.split('-')[-1].split('.')[0])):
 layer=int(path.split('-')[-1].split('.')[0]); recs=list(iter_qcap(path));r=recs[-1]
 a=r['array'].reshape(r['shape_outer_first'])[0,0].astype(np.int32) # [tokens, pools]
 nt=a.shape[0]; ns=a.shape[1]
 # rows are token positions; ignore earliest half where short-context padding/invisible pool controls dominate
 start=nt//2
 out={'layer':layer,'record_index':r['index'],'tokens':nt,'selected_pools_per_token':ns,'unique_fraction_mean':float(np.mean([len(set(x.tolist()))/ns for x in a[start:]])),'lags':{},'novelty':{}}
 for lag in [1,2,4,8,16,32,64,128]:
  js=[];newp=[]
  for i in range(start+lag,nt):
   x=set(a[i].tolist());y=set(a[i-lag].tolist());u=len(x|y)
   js.append(len(x&y)/u if u else 1.0);newp.append(len(x-y))
  out['lags'][str(lag)]={'jaccard_mean':float(np.mean(js)),'jaccard_p10':float(np.quantile(js,.1)),'jaccard_p90':float(np.quantile(js,.9)),'new_pools_mean':float(np.mean(newp)),'new_pools_p90':float(np.quantile(newp,.9))}
 # pool compress ratio 4 cells; KV per attended cell/layer = 2048B f16 K+V; indexer raw incremental not included
 lag1=out['lags']['1']; out['novelty']={
  'new_cells_per_step_mean':lag1['new_pools_mean']*4,
  'new_kv_bytes_per_step_per_layer_mean':lag1['new_pools_mean']*4*2048,
  'new_kv_bytes_per_step_10layers_sum_mean':lag1['new_pools_mean']*4*2048*10,
  'note':'multiplying by ten is not an overlap upper bound because K/V are layer-specific even when selected positions coincide; per-layer rows provide exact measured layer values'}
 rows.append(out)
print(json.dumps(rows,indent=2))
meanlag={str(l):float(np.mean([r['lags'][str(l)]['jaccard_mean'] for r in rows])) for l in [1,2,4,8,16,32,64,128]}
newmean=float(np.mean([r['lags']['1']['new_pools_mean'] for r in rows]))
summary={'schema':'qwen4boom.indexer-temporal-stability.v1','status':'MEASURED_REAL_PRODUCTION_PREFILL_PROXY_NOT_DECODE_OR_TARGET','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'source':'production q3d6 hybrid GGUF, mixed_activation_calib_large ctx8192/chunk1, indexer_top_k capture, final 512x512 record for positions 7680-8191 where n_pool=2048 and top512 is genuinely sparse','layers':rows,'cross_layer_mean_lag_jaccard':meanlag,'cross_layer_mean_new_pools_lag1':newmean,'estimated_new_kv_bytes_per_token_mean_upper_10layers':newmean*4*2048*10,'estimated_new_kv_bytes_per_token_at_100toks_upper':newmean*4*2048*10*100,'interpretation':'High lag-1 overlap would support hot/cold KV reuse; low overlap closes cold/spilled exact-KV routes under strict SSD. This is prefill positional adjacency proxy, not true autoregressive decode; positions are the final 512-token prefill window of an 8192-token context, where selection is genuinely sparse; domain/task generality and true autoregressive decode are unproven.'}
json.dump(summary,open(base+'/INDEXER_TEMPORAL_STABILITY.json','w'),indent=2)
print('mean lag',meanlag);print('new pools',newmean,'B/token upper',newmean*4*2048*10,'B/s@100',newmean*4*2048*10*100)
