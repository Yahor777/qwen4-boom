import subprocess,os,hashlib,json,re,statistics
M='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf';outdir='/tmp/gdnfusion';os.makedirs(outdir,exist_ok=True)
base=os.environ.copy();base.update({'LD_LIBRARY_PATH':'/tmp/pr67-vulkan-build/bin','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_PERF_LOGGER':'1','LLAMA_Q4EXP_SPLIT_HC_SCALE':'1'})
res={}
for label,dis in [('base','1'),('gdnfusion',None)]:
 env=base.copy()
 if dis:env['LLAMA_VK_DISABLE_GDN_QK_SCALE_FUSION']=dis
 cmd=['/tmp/pr67-vulkan-build/bin/llama-completion','-m',M,'-c','192','-b','1','-ub','1','-ngl','all','-t','4','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','-p','2+2=','-n','16','--temp','0','--seed','123','--no-warmup','-no-cnv','--simple-io']
 p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 open(f'{outdir}/perf_{label}.err','wb').write(p.stderr);open(f'{outdir}/perf_{label}.out','wb').write(p.stdout)
 # parse per-token blocks after first
 sections=p.stderr.decode('utf-8','ignore').split('Vulkan Timings:\n')[1:]
 parsed=[]
 for sec in sections:
  body=sec.split('-----------------')[0]
  total=None;ops={}
  for line in body.splitlines():
   m=re.match(r'(.*?): (\d+) x ([0-9.]+) us = ([0-9.]+) us',line)
   if m: ops[m.group(1)]={'count':int(m.group(2)),'per_us':float(m.group(3)),'total_us':float(m.group(4))}
   mt=re.match(r'Total time: ([0-9.]+) us',line)
   if mt:total=float(mt.group(1))
  if total is not None:parsed.append({'total_us':total,'ops':ops})
 # use decode-like blocks excluding first prompt processing: blocks with GATED_DELTA_NET count 1
 dec=[x for x in parsed if x['ops'].get('GATED_DELTA_NET',{}).get('count')==1]
 res[label]={'rc':p.returncode,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'decode_blocks':len(dec),'total_median_us':statistics.median([x['total_us'] for x in dec]) if dec else None,'op_totals':{}}
 for key in sorted(set().union(*[x['ops'].keys() for x in dec])) if dec else []:
  vals=[x['ops'].get(key,{}).get('total_us',0.0) for x in dec]
  cnt=[x['ops'].get(key,{}).get('count',0) for x in dec]
  res[label]['op_totals'][key]={'median_total_us':statistics.median(vals),'median_count':statistics.median(cnt)}
print('stdout exact',res['base']['stdout_sha256']==res['gdnfusion']['stdout_sha256'])
print('total medians',res['base']['total_median_us'],res['gdnfusion']['total_median_us'])
for k in ['SCALE','RMS_NORM(128,16,1,1)','RMS_NORM_SCALE RMS_NORM(128,16,1,1)','RMS_NORM_SCALE','GATED_DELTA_NET']:
 print(k,res['base']['op_totals'].get(k),res['gdnfusion']['op_totals'].get(k))
json.dump(res,open(outdir+'/gdn_scale_perf.json','w'),indent=2)
