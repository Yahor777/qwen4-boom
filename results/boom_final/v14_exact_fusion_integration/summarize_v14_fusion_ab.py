#!/usr/bin/env python3
import hashlib,json,re,statistics
from pathlib import Path

ROOT=Path(__file__).parent
RAW=ROOT/'raw'
VK_RE=re.compile(r'^(.*): (\d+) x ([0-9.]+) us = ([0-9.e+]+) us')

def sha256_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def parse_vk(path,outputs):
 try: lines=Path(path).read_text(errors='replace').splitlines()
 except Exception: return None
 active=False;ops={};total_us=None
 for line in lines:
  if line.strip()=='Vulkan Timings:': active=True; continue
  if active and line.startswith('Total time:'):
   try: total_us=float(line.split(':',1)[1].strip().split()[0])
   except Exception: pass
   continue
  if not active: continue
  m=VK_RE.match(line)
  if m:
   name,count,avg,total=m.group(1),int(m.group(2)),float(m.group(3)),float(m.group(4))
   ops[name]={'count':count,'avg_us':avg,'total_us':total}
 if not ops: return None
 interesting={}
 for name,v in ops.items():
  base=name.split('(')[0]
  key=None
  if base.startswith('SCALE_SILU'): key='SCALE_SILU_fused'
  elif base.startswith('SCALE_SIGMOID'): key='SCALE_SIGMOID_fused'
  elif base.startswith('HC_POST_GATE'): key='HC_POST_GATE_SCALE'
  elif base.startswith('SCALE'): key='SCALE'
  elif base.startswith('SIGMOID'): key='SIGMOID'
  elif base.startswith('SILU'): key='SILU'
  elif base.startswith('GATED_DELTA_NET'): key='GATED_DELTA_NET'
  if key:
   x=interesting.setdefault(key,{'count':0,'total_us':0.0})
   x['count']+=v['count'];x['total_us']+=v['total_us']
 for x in interesting.values(): x['ms_per_output']=x['total_us']/1000/outputs if outputs else None
 return {'total_us':total_us,'op_count':len(ops),'interesting':interesting,'all_ops_top':sorted(ops.items(),key=lambda kv:kv[1]['total_us'],reverse=True)[:20]}

def load_run(d):
 probe=json.loads((d/'streaming_external_mtp_probe.json').read_text())
 arm=probe['arms'][0]; rows=arm['rows']
 out={'label':d.name,'server':arm['server_cmd'][0],'server_sha256':sha256_file(arm['server_cmd'][0]),'server_cmd':arm['server_cmd'],
      'model':probe['model'],'environment':probe.get('environment'),'startup_seconds':arm['startup_seconds'],'memory_initial':arm.get('memory_initial'),'memory_final':arm.get('memory_final'),
      'max_process_vram_mib':max((x.get('process_memory_mib') or 0 for x in arm.get('gpu_samples',[])),default=None),
      'rows':[]}
 outputs=0;decode_ms=0;wall=0;readb=0;cpu=0
 for r in rows:
  t=r.get('timings') or {};n=t.get('predicted_n') or len(r.get('tokens') or []);ms=t.get('predicted_ms') or 0
  outputs+=n;decode_ms+=ms;wall+=r.get('wall_seconds') or 0;readb+=r.get('process_read_bytes_delta') or 0;cpu+=r.get('process_cpu_seconds_delta') or 0
  out['rows'].append({'case':r['case'],'repeat':r['repeat'],'accepted_output_tokens':n,'decode_ms':ms,'decode_tps_n_over_ms':1000*n/ms if ms else None,'wall_seconds':r['wall_seconds'],'end_to_end_tps':n/(r['wall_seconds'] or 1),'process_read_bytes_delta':r.get('process_read_bytes_delta'),'read_bytes_per_accepted_output':(r.get('process_read_bytes_delta') or 0)/n if n else None,'process_cpu_seconds_delta':r.get('process_cpu_seconds_delta'),'tokens_sha256':r.get('tokens_sha256'),'content_sha256':r.get('content_sha256')})
 out.update({'outputs':outputs,'accepted_decode_tps_weighted':outputs*1000/decode_ms if decode_ms else None,'accepted_end_to_end_tps':outputs/wall if wall else None,'process_read_bytes':readb,'read_mb_per_accepted_output':readb/outputs/1e6 if outputs else None,'process_cpu_ms_per_output':cpu*1000/outputs if outputs else None,'vulkan_perf':parse_vk(d/(arm['label']+'.server.log'),outputs)})
 return out

def pair_compare(a,b):
 # rows are keyed by case+repeat, never zipped blindly
 am={(r['case'],r['repeat']):r for r in a['rows']};bm={(r['case'],r['repeat']):r for r in b['rows']}
 keys=sorted(set(am)&set(bm))
 ratios=[];byte_ratios=[];exact=True
 rows=[]
 for k in keys:
  x,y=am[k],bm[k]
  ok=x['tokens_sha256']==y['tokens_sha256'] and x['content_sha256']==y['content_sha256']
  exact=exact and ok
  ratios.append(y['decode_tps_n_over_ms']/x['decode_tps_n_over_ms'])
  byte_ratios.append(y['read_bytes_per_accepted_output']/x['read_bytes_per_accepted_output'])
  rows.append({'case':k[0],'repeat':k[1],'token_content_exact':ok,'decode_ratio_v14_over_v13':ratios[-1],'read_bytes_ratio_v14_over_v13':byte_ratios[-1],'v13_decode_tps':x['decode_tps_n_over_ms'],'v14_decode_tps':y['decode_tps_n_over_ms'],'v13_read_mb_per_output':x['read_bytes_per_accepted_output']/1e6,'v14_read_mb_per_output':y['read_bytes_per_accepted_output']/1e6})
 def stat(xs): return {'mean':statistics.mean(xs),'stdev':statistics.stdev(xs) if len(xs)>1 else 0.0,'min':min(xs),'max':max(xs),'values':xs}
 return {'paired_rows':rows,'exact_tokens_content_all_paired_rows':exact,'decode_ratio_stats':stat(ratios),'read_bytes_ratio_stats':stat(byte_ratios),
 'weighted':{'v13_decode_tps':a['accepted_decode_tps_weighted'],'v14_decode_tps':b['accepted_decode_tps_weighted'],'v14_over_v13_decode_ratio':b['accepted_decode_tps_weighted']/a['accepted_decode_tps_weighted'],'v13_end_to_end_tps':a['accepted_end_to_end_tps'],'v14_end_to_end_tps':b['accepted_end_to_end_tps'],'v14_over_v13_end_to_end_ratio':b['accepted_end_to_end_tps']/a['accepted_end_to_end_tps'],'v13_read_mb_per_output':a['read_mb_per_accepted_output'],'v14_read_mb_per_output':b['read_mb_per_accepted_output'],'v14_minus_v13_read_mb_per_output':b['read_mb_per_accepted_output']-a['read_mb_per_accepted_output'],'v13_max_process_vram_mib':a['max_process_vram_mib'],'v14_max_process_vram_mib':b['max_process_vram_mib'],'v14_minus_v13_process_vram_mib':(b['max_process_vram_mib'] or 0)-(a['max_process_vram_mib'] or 0),'v13_cpu_ms_per_output':a['process_cpu_ms_per_output'],'v14_cpu_ms_per_output':b['process_cpu_ms_per_output']},
 'profiler_interesting':{k:{'v13':(a.get('vulkan_perf') or {}).get('interesting',{}).get(k),'v14':(b.get('vulkan_perf') or {}).get('interesting',{}).get(k),'delta_ms_per_output':(((b.get('vulkan_perf') or {}).get('interesting',{}).get(k) or {}).get('ms_per_output') or 0)-(((a.get('vulkan_perf') or {}).get('interesting',{}).get(k) or {}).get('ms_per_output') or 0)} for k in sorted(set((a.get('vulkan_perf') or {}).get('interesting',{}))|set((b.get('vulkan_perf') or {}).get('interesting',{})))}}

def main():
 runs={}
 for d in sorted(RAW.glob('cache*_v*')):
  if (d/'streaming_external_mtp_probe.json').exists(): runs[d.name]=load_run(d)
 out={'schema':'qwen4boom.v14-exact-fusion-integration-ab.v1','status':'T4_LINUX_VULKAN_DIAGNOSTIC_ONLY_NOT_RX570_PROOF','runs':runs,'comparisons':{},'patch_inputs':{'hc_scale_unary_patch_sha256':'8c7d2a650cd4d32b4829163e237f55d767161fb1536e0627009b7fd6a67059db','gdn_qk_scale_patch_sha256':'27c2f29477aa7108fcc56418664cc1c08b98afa8dfdf9de6628b6d819bb01b8a'},'boundary':'nospec denseC/noNextn cache3072/4096 math+code short-context paired diagnostic; process bytes are request-lifetime process counters; no sampling-distribution proof'}
 for cache in (3072,4096):
  a=runs.get(f'cache{cache}_v13');b=runs.get(f'cache{cache}_v14')
  if a and b: out['comparisons'][f'cache{cache}']=pair_compare(a,b)
 # ABAB cache3072 order controls, when present. These are not independent repetitions;
 # they only bound arm-order/cache-warming confounding in the primary v13->v14 sequence.
 controls={}
 for name,a,b in [
  ('v14_initial_over_v13_reverse','cache3072_v14','cache3072_v13_reverse'),
  ('v14_reverse_over_v13_reverse','cache3072_v14_reverse','cache3072_v13_reverse'),
  ('v13_reverse_over_v13_initial','cache3072_v13_reverse','cache3072_v13'),
  ('v14_reverse_over_v14_initial','cache3072_v14_reverse','cache3072_v14'),
 ]:
  if runs.get(a) and runs.get(b): controls[name]=pair_compare(runs[b],runs[a])
 if controls: out['cache3072_order_controls']=controls
 dest=ROOT/'V14_EXACT_FUSION_INTEGRATION_AB.json'
 dest.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({'out':str(dest),'sha256':sha256_file(dest),'status':out['status']},indent=2))
if __name__=='__main__':main()
