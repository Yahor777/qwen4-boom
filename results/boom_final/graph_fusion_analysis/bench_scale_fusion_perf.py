import subprocess,os,hashlib,json,re,statistics
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf';outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/graph_fusion_analysis'
base=os.environ.copy();base.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_PERF_LOGGER':'1'})
for label in ['base','split']:
 env=base.copy()
 if label=='split':env['LLAMA_Q4EXP_SPLIT_HC_SCALE']='1'
 cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','192','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','16','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 open(f'{outdir}/perf16_{label}.err','wb').write(p.stderr);open(f'{outdir}/perf16_{label}.out','wb').write(p.stdout)
 print(label,'rc',p.returncode,'outsha',hashlib.sha256(p.stdout).hexdigest())
