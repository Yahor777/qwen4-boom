import subprocess,time,os,json,glob,re
import urllib.request
p=subprocess.Popen(['python3','/tmp/test_final_rs_smoke.py'],stdout=open('/tmp/final_valid_rs_smoke_monitored.out','w'),stderr=subprocess.STDOUT)
samples=[]
clk=os.sysconf(os.sysconf_names['SC_CLK_TCK'])
def read_cpu(pid):
    try:
        parts=open(f'/proc/{pid}/stat').read().split()
        return int(parts[13])+int(parts[14])
    except: return None
def gpu():
    try:
        s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
        a,b=[float(x.strip()) for x in s.split(',')]
        return a,b
    except: return None,None
start=time.time();prev={}
while p.poll() is None:
    pids=[]
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.path.basename(os.readlink(f'/proc/{pid}/exe')) == 'llama-server' and '--port' in open(f'/proc/{pid}/cmdline','rb').read().decode('utf-8','ignore').replace('\0',' ') and ' 9983 ' in open(f'/proc/{pid}/cmdline','rb').read().decode('utf-8','ignore').replace('\0',' ')+' ':
                pids.append(int(pid))
        except: pass
    tot=sum(x or 0 for x in map(read_cpu,pids)) if pids else None
    gu,gm=gpu(); now=time.time()
    entry={'t':round(now-start,3),'gpu_util_pct':gu,'gpu_mem_mib':gm,'cpu_jiffies':tot,'pids':pids}
    if pids and pids[0] in prev and tot is not None:
        dt=now-prev[pids[0]][0]; dj=tot-prev[pids[0]][1]
        entry['cpu_util_pct_one_core_scale']=round(100*(dj/clk)/dt,1) if dt>0 else None
    if pids: prev[pids[0]]=(now,tot)
    samples.append(entry);time.sleep(0.5)
rc=p.wait()
valid=[x.get('cpu_util_pct_one_core_scale') for x in samples if x.get('cpu_util_pct_one_core_scale') is not None]
res={'rc':rc,'samples':samples,'peak_gpu_util_pct':max([x['gpu_util_pct'] for x in samples if x['gpu_util_pct'] is not None],default=None),'peak_gpu_mem_mib':max([x['gpu_mem_mib'] for x in samples if x['gpu_mem_mib'] is not None],default=None),'peak_cpu_pct_one_core_scale':max(valid,default=None),'mean_cpu_pct_one_core_scale':sum(valid)/len(valid) if valid else None}
open('/tmp/final_valid_rs_smoke_resources.json','w').write(json.dumps(res,indent=2)+'\n')
print(json.dumps({k:v for k,v in res.items() if k!='samples'}))
