import subprocess,os,hashlib,json,time,re
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
baseenv=os.environ.copy();baseenv.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_IO_MAX_BPS':'800000000','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'})
cmd=[exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
configs={'pipeline_v3':{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1'},'qd2_producer':{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ':'1'}}
out={'schema':'qwen4boom.parallel-read-paced-matrix.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rate_bps':800000000,'rows':[]}
for cfg,extra in configs.items():
 env=baseenv.copy();env.update(extra); lp=f'/tmp/{cfg}.pacedledger.json';env['LLAMA_BOOM_IO_RATE_LEDGER']=lp
 t=time.time();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE);wall=time.time()-t
 err=r.stderr.decode(errors='replace');m=re.findall(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs',err);ms=runs=None
 if m: ms=float(m[-1][0]);runs=int(m[-1][1])
 row={'config':cfg,'rc':r.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(r.stdout).hexdigest(),'eval_ms_total':ms,'eval_runs':runs,'decode_ms_per_token':ms/runs if ms and runs else None,'decode_tok_s':1000*runs/ms if ms and runs else None,'ioledger':json.load(open(lp)) if os.path.exists(lp) else None}
 out['rows'].append(row);print({k:row[k] for k in ['config','rc','stdout_sha256','decode_ms_per_token','decode_tok_s']},flush=True)
open('/tmp/parallel_paced_matrix.json','w').write(json.dumps(out,indent=2))
