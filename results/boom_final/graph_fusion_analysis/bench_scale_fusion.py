import subprocess,os,time,json,hashlib,re,statistics,threading
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/graph_fusion_analysis'
os.makedirs(outdir,exist_ok=True)
baseenv=os.environ.copy();baseenv.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1'})
cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','256','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
results={}
for label,extra in [('baseline_combined_scale',{}),('split_scale_fusion',{'LLAMA_Q4EXP_SPLIT_HC_SCALE':'1'})]:
 env=baseenv.copy();env.update(extra)
 samples=[];stop=False
 def sampler():
  while not stop:
   try:
    x=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
    samples.append({'gpu_util_pct':float(x[0]),'mem_mib':float(x[1]),'power_w':float(x[2])})
   except Exception:pass
   time.sleep(0.2)
 t=threading.Thread(target=sampler);t.start()
 t0=time.time();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE);wall=time.time()-t0
 stop=True;t.join()
 open(f'{outdir}/{label}.out','wb').write(p.stdout);open(f'{outdir}/{label}.err','wb').write(p.stderr)
 txt=p.stderr.decode('utf8','replace')
 m=list(re.finditer(r'eval time\s*=\s*([0-9.]+) ms /\s*(\d+) runs.*?([0-9.]+) tokens per second',txt))[-1]
 results[label]={'returncode':p.returncode,'wall_s':wall,'eval_ms':float(m.group(1)),'runs':int(m.group(2)),'tok_s':float(m.group(3)),'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stdout':p.stdout.decode('utf8','replace'),'gpu_samples':samples,'gpu_util_median_pct':statistics.median([x['gpu_util_pct'] for x in samples]) if samples else None,'gpu_mem_max_mib':max([x['mem_mib'] for x in samples]) if samples else None}
results['comparison']={'tok_s_speedup':results['split_scale_fusion']['tok_s']/results['baseline_combined_scale']['tok_s'],'stdout_exact_match':results['split_scale_fusion']['stdout_sha256']==results['baseline_combined_scale']['stdout_sha256'],'eval_ms_reduction_pct':100*(1-results['split_scale_fusion']['eval_ms']/results['baseline_combined_scale']['eval_ms'])}
fp=outdir+'/scale_fusion_ab_results.json';json.dump(results,open(fp,'w'),indent=2)
print(fp,hashlib.sha256(open(fp,'rb').read()).hexdigest(),json.dumps({k:v for k,v in results['comparison'].items()},indent=2))
print('baseline',results['baseline_combined_scale']['tok_s'],'split',results['split_scale_fusion']['tok_s'],'match',results['comparison']['stdout_exact_match'])
