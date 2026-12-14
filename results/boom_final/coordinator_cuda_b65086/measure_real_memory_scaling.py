#!/usr/bin/env python3
import subprocess,re,json,os,time,hashlib
base='/home/ubuntu/repos/qwen4-boom/results/boom_final/coordinator_cuda_b65086'
exe='/home/ubuntu/build-llama-qwen4-cuda/bin/llama-cli';model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
env=os.environ.copy();env['LD_LIBRARY_PATH']='/home/ubuntu/.local/lib/python3.10/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
def mib(line):
 m=re.search(r'=\s*([0-9.]+) MiB',line);return float(m.group(1)) if m else None
rows=[]
for ctx,npseq in [(256,1),(8192,1),(32768,1),(131072,1),(8192,2),(32768,2)]:
 name=f'mem_ctx{ctx}_np{npseq}'
 cmd=[exe,'-v','-m',model,'-p','Hi','-n','1','--ctx-size',str(ctx),'-ngl','0','-t','2','--threads-batch','2','--parallel',str(npseq),'--ctx-checkpoints','0','--no-display-prompt']
 t=time.time();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env);so,se=p.communicate();wall=time.time()-t
 open(f'{base}/{name}.stderr','wb').write(se);open(f'{base}/{name}.stdout','wb').write(so)
 text=se.decode(errors='replace')
 kv=rec=None;idx={}
 for line in text.splitlines():
  if 'llama_kv_cache: size =' in line:kv=mib(line)
  if 'llama_memory_recurrent: size =' in line:rec=mib(line)
  if 'compact indexer rows:' in line:
   vals={k:int(v) for k,v in re.findall(r'(raw|pooled|rows/stream|live rows) = (\d+)',line.replace('rows/stream','rows_stream'))}
   # simpler manual below
   m=re.search(r'raw = (\d+) bytes, pooled = (\d+) bytes, rows/stream = (\d+), live rows = (\d+)',line)
   if m:idx={'raw_bytes':int(m.group(1)),'pooled_bytes':int(m.group(2)),'rows_per_stream':int(m.group(3)),'live_rows':int(m.group(4))}
 rows.append({'ctx_size':ctx,'parallel':npseq,'rc':p.returncode,'wall_seconds':wall,'kv_mib':kv,'recurrent_mib':rec,'indexer_rows':idx,'stderr_sha256':hashlib.sha256(se).hexdigest(),'stdout_sha256':hashlib.sha256(so).hexdigest(),'command':cmd,'boundary':'allocation-time real production-artifact measurement on cloud Linux/T4-capable build with ngl0; tiny prompt only, not long-context quality or speed proof'})
 print(ctx,npseq,kv,rec,idx,p.returncode)
out={'schema':'qwen4boom.real-memory-scaling.v1','status':'MEASURED_REAL_PRODUCTION_ALLOCATION_CLOUD_NOT_TARGET_QUALITY','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rows':rows,'interpretation':'Production qwen4exp has fixed recurrent state per sequence plus linear sparse-attention KV/indexer state. Use rows for exact measured allocations; do not conflate total ctx cells with per-sequence context under --parallel.'}
with open(f'{base}/REAL_MEMORY_SCALING.json','w') as f:json.dump(out,f,indent=2)
