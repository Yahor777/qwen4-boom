import subprocess,os,json,hashlib,re
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/graph_fusion_analysis'
baseenv=os.environ.copy();baseenv.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1'})
prompts={'math':'2+2=','code':'def fibonacci(n):','english':'The capital of France is','russian':'Столица России —'}
results=[]
for pi,(pn,prompt) in enumerate(prompts.items()):
 for label in ['base','split']:
  env=baseenv.copy()
  if label=='split':env['LLAMA_Q4EXP_SPLIT_HC_SCALE']='1'
  cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','192','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p',prompt,'-n','12','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
  p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  results.append({'prompt':pn,'label':label,'rc':p.returncode,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stdout':p.stdout.decode('utf8','replace')})
summary={'schema':'qwen4boom.scale-fusion-greedy-controls.v1','results':results,'per_prompt':{}}
for pn in prompts:
 a=[r for r in results if r['prompt']==pn]
 summary['per_prompt'][pn]={'exact_stdout_match':a[0]['stdout_sha256']==a[1]['stdout_sha256'],'base_sha256':a[0]['stdout_sha256'],'split_sha256':a[1]['stdout_sha256']}
summary['all_prompts_exact']=all(x['exact_stdout_match'] for x in summary['per_prompt'].values())
fp=outdir+'/scale_fusion_greedy_controls.json';json.dump(summary,open(fp,'w'),indent=2)
print(fp,hashlib.sha256(open(fp,'rb').read()).hexdigest(),json.dumps(summary['per_prompt'],indent=2),'all',summary['all_prompts_exact'])
