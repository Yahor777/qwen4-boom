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
configs={
 'baseline_unpinned_sync':{},
 'pinned_sync':{'LLAMA_BOOM_EXPERT_STREAM_PINNED_STAGE':'1'},
 'pinned_pipeline4':{'LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1'},
}
rows=[]
for name,extra in configs.items():
 env=baseenv.copy();env.update(extra)
 t0=time.perf_counter()
 p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=180)
 wall=time.perf_counter()-t0
 open(f'{outdir}/{name}.stdout','wb').write(p.stdout)
 open(f'{outdir}/{name}.stderr','wb').write(p.stderr)
 text=p.stderr.decode('utf-8','replace')
 m=re.search(r'eval time =\s+([0-9.]+) ms /\s+(\d+) runs\s+\(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)',text)
 row={'config':name,'rc':p.returncode,'wall_s':wall,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stdout_len':len(p.stdout),'stderr_sha256':hashlib.sha256(p.stderr).hexdigest(),'pinned_log':'pinned expert stream stage' in text}
 if m: row.update(eval_ms_total=float(m.group(1)),eval_runs=int(m.group(2)),decode_ms_per_token=float(m.group(3)),decode_tok_s=float(m.group(4)))
 rows.append(row)
 print(json.dumps(row))
open(f'{outdir}/ab_results.json','w').write(json.dumps({'schema':'qwen4boom.expert-upload-pipeline-ab.v1','command':cmd,'environment_base':{k:baseenv.get(k) for k in ['LLAMA_BOOM_STREAM_EXPERTS','LLAMA_BOOM_IO_FAIL_CLOSED','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT','GGML_VK_DISABLE_COOPMAT','GGML_VK_DISABLE_COOPMAT2','GGML_VK_DISABLE_BFLOAT16','GGML_VK_DISABLE_F16']},'runs':rows},indent=2))
