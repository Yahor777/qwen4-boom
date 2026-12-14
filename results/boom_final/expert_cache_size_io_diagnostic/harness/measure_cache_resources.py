import subprocess,os,hashlib,json,time,re
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
base=os.environ.copy();base.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'})
out={'schema':'qwen4boom.cache-size-resources.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rows':[]}
for mib in [1024,2048,3072]:
 env=base.copy();env['LLAMA_BOOM_EXPERT_STREAM_STATS_JSON']=f'/tmp/cache{mib}.stats.json'
 cmd=['/usr/bin/time','-v',exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib',str(mib),'--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 t=time.time();p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 peakgpu=0;samples=[]
 while p.poll() is None:
  q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,text=True)
  total=0
  for line in q.stdout.strip().splitlines():
   parts=[x.strip() for x in line.split(',')]
   if len(parts)>=2 and parts[0].isdigit():
    try:total+=int(parts[1])
    except:pass
  samples.append(total);peakgpu=max(peakgpu,total)
  time.sleep(0.15)
 so,se=p.communicate();wall=time.time()-t
 err=se.decode(errors='replace')
 mm=re.search(r'Maximum resident set size \(kbytes\): (\d+)',err); maxrss=int(mm.group(1)) if mm else None
 em=re.findall(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs',err);ms=runs=None
 if em:ms=float(em[-1][0]);runs=int(em[-1][1])
 stats=json.load(open(f'/tmp/cache{mib}.stats.json')) if os.path.exists(f'/tmp/cache{mib}.stats.json') else None
 row={'cache_mib':mib,'rc':p.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(so).hexdigest(),'decode_ms_per_token':ms/runs if ms and runs else None,'decode_tok_s':1000*runs/ms if ms and runs else None,'maxrss_kib':maxrss,'gpu_samples_mib':samples,'peak_gpu_compute_apps_mib':peakgpu,'stats':stats}
 out['rows'].append(row);print({k:row[k] for k in ['cache_mib','rc','decode_ms_per_token','maxrss_kib','peak_gpu_compute_apps_mib']},flush=True)
open('/tmp/cache_resources.json','w').write(json.dumps(out,indent=2))
