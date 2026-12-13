import subprocess,os,hashlib,json,re
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf';outdir='/tmp/gdnfusion';os.makedirs(outdir,exist_ok=True)
base=os.environ.copy();base.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','LLAMA_LOGIT_HASH_DEBUG':'1','LLAMA_Q4EXP_SPLIT_HC_SCALE':'1'})
res={}
for label,dis in [('base','1'),('gdnfusion',None)]:
 env=base.copy()
 if dis:env['LLAMA_VK_DISABLE_GDN_QK_SCALE_FUSION']=dis
 cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','192','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','12','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 open(f'{outdir}/{label}.err','wb').write(p.stderr);open(f'{outdir}/{label}.out','wb').write(p.stdout)
 hashes=re.findall(rb'LOGIT_HASH n_outputs=(\d+) n_vocab=(\d+) sha_fnv=([0-9a-f]+)',p.stderr)
 res[label]={'rc':p.returncode,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'logit_hashes':[x[2].decode() for x in hashes],'hash_count':len(hashes)}
res['comparison']={'logit_hash_sequence_exact':res['base']['logit_hashes']==res['gdnfusion']['logit_hashes'],'stdout_exact':res['base']['stdout_sha256']==res['gdnfusion']['stdout_sha256'],'first_diff_index':next((i for i,(a,b) in enumerate(zip(res['base']['logit_hashes'],res['gdnfusion']['logit_hashes'])) if a!=b),None)}
print(json.dumps(res['comparison'],indent=2));print('counts',res['base']['hash_count'],res['gdnfusion']['hash_count'],'rc',res['base']['rc'],res['gdnfusion']['rc']);print('base',res['base']['logit_hashes'][:4]);print('fuse',res['gdnfusion']['logit_hashes'][:4])
json.dump(res,open(outdir+'/gdn_scale_logithash.json','w'),indent=2)
