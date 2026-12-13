import subprocess,os,hashlib,json,re
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf';outdir='/home/ubuntu/repos/qwen4-boom/results/boom_final/graph_fusion_analysis'
base=os.environ.copy();base.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','LLAMA_LOGIT_HASH_DEBUG':'1'})
res={}
for label in ['base','split']:
 env=base.copy()
 if label=='split':env['LLAMA_Q4EXP_SPLIT_HC_SCALE']='1'
 cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','192','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','12','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 open(f'{outdir}/logithash_{label}.err','wb').write(p.stderr)
 hashes=re.findall(rb'LOGIT_HASH n_outputs=(\d+) n_vocab=(\d+) sha_fnv=([0-9a-f]+)',p.stderr)
 res[label]={'rc':p.returncode,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'logit_hashes':[x[2].decode() for x in hashes],'hash_count':len(hashes)}
res['comparison']={'logit_hash_sequence_exact':res['base']['logit_hashes']==res['split']['logit_hashes'],'stdout_exact':res['base']['stdout_sha256']==res['split']['stdout_sha256'],'hash_count_base':res['base']['hash_count'],'hash_count_split':res['split']['hash_count'],'first_diff_index':next((i for i,(a,b) in enumerate(zip(res['base']['logit_hashes'],res['split']['logit_hashes'])) if a!=b),None)}
fp=outdir+'/scale_fusion_logithash_control.json';json.dump(res,open(fp,'w'),indent=2)
print(fp,hashlib.sha256(open(fp,'rb').read()).hexdigest(),json.dumps(res['comparison'],indent=2))
print('base',res['base']['logit_hashes'][:5]);print('split',res['split']['logit_hashes'][:5])
