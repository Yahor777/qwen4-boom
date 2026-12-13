import subprocess,os,hashlib,json,time,re
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
baseenv=os.environ.copy();baseenv.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'})
out={'schema':'qwen4boom.cache-size-matrix.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rows':[]}
for mib in [1024,2048,3072]:
 cmd=[exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib',str(mib),'--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 env=baseenv.copy();t=time.time();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE);wall=time.time()-t
 err=r.stderr.decode(errors='replace');m=re.findall(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs',err);ms=runs=None
 if m:ms=float(m[-1][0]);runs=int(m[-1][1])
 row={'cache_mib':mib,'rc':r.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(r.stdout).hexdigest(),'stdout_len':len(r.stdout),'eval_ms_total':ms,'eval_runs':runs,'decode_ms_per_token':ms/runs if ms and runs else None,'decode_tok_s':1000*runs/ms if ms and runs else None,'stderr_tail':err[-1200:]}
 out['rows'].append(row);print({k:row[k] for k in ['cache_mib','rc','stdout_sha256','decode_ms_per_token','decode_tok_s']},flush=True)
open('/tmp/cache_matrix.json','w').write(json.dumps(out,indent=2))
