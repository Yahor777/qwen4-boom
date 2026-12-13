import subprocess,os,time,json,hashlib,re,statistics
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/graph_fusion_analysis'
baseenv=os.environ.copy();baseenv.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1'})
cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','256','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','32','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
runs=[]
# interleave and discard nothing; page-cache state is part of hostcache but alternating exposes ordering noise
for round,label in [(1,'split'),(1,'base'),(2,'base'),(2,'split')]:
 env=baseenv.copy()
 if label=='split':env['LLAMA_Q4EXP_SPLIT_HC_SCALE']='1'
 t0=time.time();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE);wall=time.time()-t0
 txt=p.stderr.decode('utf8','replace');ms=list(re.finditer(r'eval time\s*=\s*([0-9.]+) ms /\s*(\d+) runs.*?([0-9.]+) tokens per second',txt))[-1]
 runs.append({'round':round,'label':label,'tok_s':float(ms.group(3)),'eval_ms':float(ms.group(1)),'wall_s':wall,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'rc':p.returncode})
 open(f'{outdir}/repeat{round}_{label}.out','wb').write(p.stdout);open(f'{outdir}/repeat{round}_{label}.err','wb').write(p.stderr)
res={'schema':'qwen4boom.scale-fusion-repeat.v1','runs':runs}
for label in ['base','split']:
 xs=[r['tok_s'] for r in runs if r['label']==label];res[label+'_tok_s_median']=statistics.median(xs);res[label+'_tok_s_values']=xs
res['median_speedup']=res['split_tok_s_median']/res['base_tok_s_median']
res['stdout_all_equal']=len({r['stdout_sha256'] for r in runs})==1
fp=outdir+'/scale_fusion_repeat_results.json';json.dump(res,open(fp,'w'),indent=2)
print(fp,hashlib.sha256(open(fp,'rb').read()).hexdigest(),json.dumps(res,indent=2))
