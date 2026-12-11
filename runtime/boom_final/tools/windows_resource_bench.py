#!/usr/bin/env python3
"""Windows/RX570 llama-cli resource and speed probe.

Measures real process telemetry; it does not claim strict kernel/driver attribution beyond
what Windows performance counters and psutil expose.
"""
from __future__ import annotations
import argparse, csv, json, re, subprocess, time
from pathlib import Path

try:
    import psutil
except Exception as e:
    raise SystemExit(f'psutil required: {e}')

def gpu_samples(pid:int):
    cmd=['powershell.exe','-NoProfile','-Command',"(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Select-Object InstanceName,CookedValue | ConvertTo-Json -Compress"]
    try:
        out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode('utf-8','replace').strip()
        if not out:return 0,{}
        data=json.loads(out)
        if isinstance(data,dict):data=[data]
        vals={x['InstanceName']:float(x.get('CookedValue') or 0) for x in data if x.get('InstanceName','').startswith(f'pid_{pid}_')}
        return int(max(vals.values(),default=0)),vals
    except Exception:
        return 0,{}

def parse_speed(text):
    m=re.findall(r'\[\s*Prompt:\s*([0-9.]+) t/s \| Generation:\s*([0-9.]+) t/s\s*\]',text)
    return {'prompt_tok_s':float(m[-1][0]),'generation_tok_s':float(m[-1][1])} if m else {}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--llama-cli',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--label',required=True)
    ap.add_argument('--prompt',default='What is 17 times 23? Answer with only the final number.')
    ap.add_argument('--tokens',type=int,default=64)
    ap.add_argument('--context',type=int,default=2048)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--affinity',default='0,1,2,3',help='logical processor IDs; empty means no affinity change')
    ap.add_argument('--gpu-layers',default='99')
    ap.add_argument('--moe-cache-mib',type=int,default=512)
    ap.add_argument('--moe-cache-cpu-share',type=float,default=0.5)
    ap.add_argument('--cpu-only',action='store_true')
    ap.add_argument('--extra-arg',action='append',default=[])
    args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    cmd=[args.llama_cli,'-m',args.model,'-c',str(args.context),'-ngl','0' if args.cpu_only else args.gpu_layers,'-t',str(args.threads),'--reasoning','off','-st','-p',args.prompt,'-n',str(args.tokens),'--temp','0','--top-k','1']
    if not args.cpu_only:
        cmd+=['-cmoe']
        if args.moe_cache_mib>0:cmd+=['--moe-cache-mib',str(args.moe_cache_mib),'--moe-cache-cpu-share',str(args.moe_cache_cpu_share)]
    cmd+=args.extra_arg
    stdout_path=out/(args.label+'_stdout.log');stderr_path=out/(args.label+'_stderr.log')
    with stdout_path.open('w',encoding='utf-8',errors='replace') as so,stderr_path.open('w',encoding='utf-8',errors='replace') as se:
        p=subprocess.Popen(cmd,stdout=so,stderr=se)
    proc=psutil.Process(p.pid)
    aff=[]
    if args.affinity.strip():
        aff=[int(x) for x in args.affinity.split(',') if x.strip()]
        try:proc.cpu_affinity(aff)
        except Exception:pass
    rows=[];peak={'rss':0,'private':0,'vms':0,'gpu_dedicated':0};t0=time.perf_counter()
    io0=None
    try:io0=proc.io_counters()
    except Exception:pass
    while p.poll() is None:
        try:
            mi=proc.memory_info();rss=int(mi.rss);vms=int(mi.vms);private=int(getattr(mi,'private',0) or 0)
            gpud,vals=gpu_samples(p.pid)
            io=None
            try:io=proc.io_counters()
            except Exception:pass
            row={'elapsed_s':time.perf_counter()-t0,'rss_bytes':rss,'private_bytes':private,'vms_bytes':vms,'gpu_dedicated_bytes':gpud,'io_read_bytes':int(io.read_bytes) if io else 0,'io_write_bytes':int(io.write_bytes) if io else 0}
            rows.append(row)
            peak['rss']=max(peak['rss'],rss);peak['private']=max(peak['private'],private);peak['vms']=max(peak['vms'],vms);peak['gpu_dedicated']=max(peak['gpu_dedicated'],gpud)
        except psutil.NoSuchProcess:break
        time.sleep(0.5)
    rc=p.wait();wall=time.perf_counter()-t0
    text=stdout_path.read_text(encoding='utf-8',errors='replace')
    speed=parse_speed(text)
    with (out/(args.label+'_samples.csv')).open('w',newline='') as f:
        fields=['elapsed_s','rss_bytes','private_bytes','vms_bytes','gpu_dedicated_bytes','io_read_bytes','io_write_bytes']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    io_end=None
    try:io_end=proc.io_counters()
    except Exception:pass
    io_delta={}
    if io0 and io_end:
        io_delta={'read_bytes':int(io_end.read_bytes-io0.read_bytes),'write_bytes':int(io_end.write_bytes-io0.write_bytes),'read_count':int(io_end.read_count-io0.read_count),'write_count':int(io_end.write_count-io0.write_count)}
    summary={'schema':'qwen4boom.final.windows-resource-bench.v1','status':'MEASURED_WINDOWS_RX570_IF_RUN_ON_TARGET','label':args.label,'returncode':rc,'wall_seconds':wall,'command':cmd,'affinity_logical_processors':aff,'smt_policy':'all logical processors in affinity mask; verify physical topology separately','speed':speed,'peak':peak,'io_delta_psutil_not_physical_disk_proof':io_delta,'stdout':str(stdout_path),'stderr':str(stderr_path),'samples':str(out/(args.label+'_samples.csv')),'boundary':'Windows process telemetry; GPU Dedicated Usage is per-process performance counter, psutil IO is process IO not proof of physical SSD bytes; strict page-cache/system-cache attribution remains UNVERIFIED'}
    (out/(args.label+'_summary.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'label':args.label,'rc':rc,'wall':wall,'speed':speed,'peak':peak,'out':str(out)},indent=2))
    return 0 if rc==0 else 1
if __name__=='__main__':raise SystemExit(main())
