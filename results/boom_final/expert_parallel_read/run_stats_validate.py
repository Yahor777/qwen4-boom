import subprocess,os,hashlib,json,time
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
baseenv=os.environ.copy(); baseenv.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'})
cmd=[exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','12','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
configs={'pipeline_v3':{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1'},'qd2_producer':{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ':'1'}}
out={'schema':'qwen4boom.parallel-read-stats-validation.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'runs':{}}
for cfg,extra in configs.items():
 env=baseenv.copy();env.update(extra)
 sp=f'/tmp/{cfg}.streamstats.json'; lp=f'/tmp/{cfg}.ioledger.json'
 env['LLAMA_BOOM_EXPERT_STREAM_STATS_JSON']=sp; env['LLAMA_BOOM_IO_RATE_LEDGER']=lp
 r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 row={'rc':r.returncode,'stdout_sha256':hashlib.sha256(r.stdout).hexdigest(),'stdout_len':len(r.stdout),'stats':json.load(open(sp)) if os.path.exists(sp) else None,'ioledger':json.load(open(lp)) if os.path.exists(lp) else None,'stderr_tail':r.stderr.decode(errors='replace')[-2000:]}
 out['runs'][cfg]=row
 print(cfg,row['rc'],row['stdout_sha256'], flush=True)
keys=['stream_read_requests','stream_read_bytes','stream_uploaded_bytes','stream_upload_fnv1a64','stream_upload_hash_bytes','ubatch_le_8_hits','ubatch_le_8_misses','ubatch_gt_8_hits','ubatch_gt_8_misses']
a=out['runs']['pipeline_v3']['stats'];b=out['runs']['qd2_producer']['stats']
out['comparison']={k:(a.get(k)==b.get(k),a.get(k),b.get(k)) for k in keys}
out['comparison']['stdout_exact']=(out['runs']['pipeline_v3']['stdout_sha256']==out['runs']['qd2_producer']['stdout_sha256'],out['runs']['pipeline_v3']['stdout_sha256'],out['runs']['qd2_producer']['stdout_sha256'])
for k in ['logical_read_bytes','system_read_request_bytes','system_read_returned_bytes','direct_read_bytes','alignment_padding_bytes','fallback_events','gguf_read_request_bytes','gguf_read_returned_bytes','paced_read_bytes','paced_read_requests']:
 aa=out['runs']['pipeline_v3']['ioledger'];bb=out['runs']['qd2_producer']['ioledger']
 out['comparison']['ledger_'+k]=(aa.get(k)==bb.get(k),aa.get(k),bb.get(k))
open('/tmp/parallel_stats_validation.json','w').write(json.dumps(out,indent=2))
print(json.dumps(out['comparison'],indent=2))
