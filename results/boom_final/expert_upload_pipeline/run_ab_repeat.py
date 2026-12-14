import subprocess,os,re,json,hashlib,time
outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/expert_upload_pipeline'
exe='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
cmd=[exe,'-m',model,'-c','512','-b','8','-ub','8','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
baseenv=os.environ.copy()
for k,v in {
 'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1',
 'GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1'
}.items():baseenv[k]=v
configs=[('baseline_unpinned_sync',{}),('pinned_pipeline4',{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1'})]
rows=[]
for rep in range(3):
 for name,extra in configs:
  env=baseenv.copy();env.update(extra)
  t0=time.perf_counter();p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=180);wall=time.perf_counter()-t0
  suffix=f'{name}.r{rep}'
  open(f'{outdir}/{suffix}.stdout','wb').write(p.stdout);open(f'{outdir}/{suffix}.stderr','wb').write(p.stderr)
  text=p.stderr.decode('utf-8','replace')
  m=re.search(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs\s+\(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)',text)
  row={'config':name,'repeat':rep,'rc':p.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stdout_len':len(p.stdout)}
  if m: row.update(eval_ms_total=float(m.group(1)),eval_runs=int(m.group(2)),decode_ms_per_token=float(m.group(3)),decode_tok_s=float(m.group(4)))
  rows.append(row);print(json.dumps(row),flush=True)
open(f'{outdir}/ab_repeat_results.json','w').write(json.dumps({'schema':'qwen4boom.expert-upload-pipeline-ab-repeat.v1','command':cmd,'runs':rows},indent=2))
