#!/usr/bin/env python3
import subprocess,time,json,re,os,sys
base='/home/ubuntu/repos/qwen4-boom/results/boom_final/coordinator_cuda_b65086'
model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
exe='/home/ubuntu/build-llama-qwen4-cuda/bin/llama-cli'
configs=[
 ('cpu_ngl0',['-ngl','0']),
 ('gpu8_cmoe',['-ngl','8','--cpu-moe']),
 ('gpuall_cmoe',['-ngl','all','--cpu-moe']),
 ('gpuall_ncmoe32',['-ngl','all','--n-cpu-moe','32']),
]
env=os.environ.copy();env['LD_LIBRARY_PATH']='/home/ubuntu/.local/lib/python3.10/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
out={'schema':'qwen4boom.cuda-config-screen.v1','status':'CLOUD_T4_DIAGNOSTIC_NOT_WINDOWS_RX570_NOT_STRICT_TARGET','model_sha256':'1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1','rows':[]}
def gpu():
 try:
  s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
  return int(s[0]),int(s[1])
 except:return None,None
def rss(pid):
 try:
  for l in open(f'/proc/{pid}/status'):
   if l.startswith('VmRSS:'):return int(l.split()[1])*1024
 except:pass
 return None
for name,args in configs:
 cmd=[exe,'-m',model,'-p','Write one short sentence about mathematics.','-n','64','--ctx-size','128','-t','4','--threads-batch','4','--no-display-prompt']+args
 t0=time.time();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
 peakgpu=0;peakutil=0;peakrss=0;samples=0
 while p.poll() is None:
  m,u=gpu();r=rss(p.pid)
  if m is not None:peakgpu=max(peakgpu,m);peakutil=max(peakutil,u)
  if r:peakrss=max(peakrss,r)
  samples+=1;time.sleep(.1)
 so,se=p.communicate();wall=time.time()-t0
 text=so.decode(errors='replace')
 mg=re.search(r'Generation:\s*([0-9.]+) t/s',text);mp=re.search(r'Prompt:\s*([0-9.]+) t/s',text)
 row={'config':name,'args':args,'rc':p.returncode,'wall_seconds':wall,'generation_tokens_per_second_reported':float(mg.group(1)) if mg else None,'prompt_tokens_per_second_reported':float(mp.group(1)) if mp else None,'peak_gpu_memory_mib_sampled':peakgpu,'peak_gpu_util_pct_sampled':peakutil,'peak_rss_bytes_sampled':peakrss,'stdout_sha256':__import__('hashlib').sha256(so).hexdigest(),'stderr_sha256':__import__('hashlib').sha256(se).hexdigest(),'command':cmd,'sample_count':samples,'boundary':'warm Linux page cache, single short prompt, llama-cli-reported speed; includes model load in wall but not in reported generation; not accepted-token/MTP proof'}
 open(f'{base}/{name}.stdout','wb').write(so);open(f'{base}/{name}.stderr','wb').write(se)
 out['rows'].append(row);print(name,row['generation_tokens_per_second_reported'],wall,peakgpu,peakrss)
with open(f'{base}/CUDA_CONFIG_SCREEN.json','w') as f:json.dump(out,f,indent=2)
