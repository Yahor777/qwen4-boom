#!/usr/bin/env python3
import sys,time,json,subprocess
out=sys.argv[1];dur=float(sys.argv[2]) if len(sys.argv)>2 else 3600
def cpu():
 a=[int(x) for x in open('/proc/stat').readline().split()[1:]];idle=a[3]+a[4];return sum(a),idle
def gpu():
 try:
  s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
  return {'gpu_util_pct':float(s[0]),'gpu_power_w':float(s[1]),'gpu_mem_mib':float(s[2])}
 except Exception:return {'gpu_util_pct':None,'gpu_power_w':None,'gpu_mem_mib':None}
def write(rows,t0):
 if not rows:return
 keys=[k for k in rows[0] if k!='t']
 res={'schema':'qwen4boom.job-resource-samples.v1','rows':rows,'peak':{},'median':{}}
 for k in keys:
  vals=[r[k] for r in rows if r.get(k) is not None]
  res['peak'][k]=max(vals) if vals else None
  res['median'][k]=sorted(vals)[len(vals)//2] if vals else None
 json.dump(res,open(out,'w'),indent=2)
rows=[];t0=time.time();prev=cpu()
while time.time()-t0<dur:
 time.sleep(1);cur=cpu();dt=cur[0]-prev[0];di=cur[1]-prev[1];prev=cur
 try:memavail=int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0])//1024
 except Exception:memavail=None
 rows.append({'t':round(time.time()-t0,3),'cpu_util_pct':100*(1-di/dt) if dt else None,'mem_available_mib':memavail,**gpu()})
 write(rows,t0)
