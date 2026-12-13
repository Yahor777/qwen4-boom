import subprocess,os,hashlib,json,time,re
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
base=os.environ.copy();base.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'})
prompt='Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments.'
out={'schema':'qwen4boom.cache-size-natural-n128-stats.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'prompt':prompt,'rows':[]}
for mib in [1024,2048,3072]:
 env=base.copy();env['LLAMA_BOOM_EXPERT_STREAM_STATS_JSON']=f'/tmp/cache_natural_n128_{mib}.stats.json'
 cmd=[exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib',str(mib),'--moe-cache-cpu-share','0.0','--fit','off','-p',prompt,'-n','128','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 t=time.time();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE);wall=time.time()-t
 open(f'/tmp/cache_natural_n128_{mib}.stdout','wb').write(r.stdout)
 err=r.stderr.decode(errors='replace');em=re.findall(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs',err);ms=runs=None
 if em:ms=float(em[-1][0]);runs=int(em[-1][1])
 stats=json.load(open(f'/tmp/cache_natural_n128_{mib}.stats.json'))
 row={'cache_mib':mib,'rc':r.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(r.stdout).hexdigest(),'stdout_len':len(r.stdout),'decode_ms_per_token_instrumented':ms/runs if ms and runs else None,'eval_runs':runs,'stats':stats}
 out['rows'].append(row);print({k:row[k] for k in ['cache_mib','rc','stdout_sha256','wall_s','decode_ms_per_token_instrumented']},flush=True)
open('/tmp/cache_natural_n128_stats_matrix.json','w').write(json.dumps(out,indent=2))
