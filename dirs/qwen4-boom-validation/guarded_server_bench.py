#!/usr/bin/env python3
"""Guarded Windows llama-server benchmark for Qwen4-Boom.

Development-envelope diagnostic only. It enforces owner safety stops for
system available RAM and E: free space; it measures but cannot fully enforce
attributable file-backed/cache RAM on stock mmap llama.cpp.
"""
import argparse, csv, hashlib, json, os, psutil, subprocess, threading, time, urllib.request, urllib.error
from pathlib import Path

GIB = 1024**3

def gpu_dedicated(pid):
    cmd=['powershell.exe','-NoProfile','-Command',"(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Select-Object InstanceName,CookedValue | ConvertTo-Json -Compress"]
    try:
        out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=4).decode('utf-8','replace').strip()
        if not out:return 0
        data=json.loads(out)
        if isinstance(data,dict):data=[data]
        vals=[float(x.get('CookedValue') or 0) for x in data if x.get('InstanceName','').startswith(f'pid_{pid}_')]
        return int(max(vals,default=0))
    except Exception:
        return 0

def cache_bytes():
    cmd=['powershell.exe','-NoProfile','-Command',"(Get-Counter '\\Memory\\Cache Bytes' -ErrorAction SilentlyContinue).CounterSamples[0].CookedValue"]
    try:
        out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=3).decode('ascii','replace').strip()
        return int(float(out)) if out else 0
    except Exception:
        return 0

def post_json(url,obj,timeout=720):
    data=json.dumps(obj).encode()
    req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8','replace'))

def get_json(url,timeout=10):
    with urllib.request.urlopen(url,timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8','replace'))

def terminate_tree(proc):
    try:
        p=psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            try:c.terminate()
            except Exception:pass
        p.terminate()
    except Exception:
        pass

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--label',required=True)
    ap.add_argument('--port',type=int,default=18217)
    ap.add_argument('--ctx',type=int,default=2048)
    ap.add_argument('--tokens',type=int,default=256)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--affinity',default='0,1,2,3')
    ap.add_argument('--gpu-layers',default='99')
    ap.add_argument('--moe-cache-mib',type=int,default=512)
    ap.add_argument('--moe-cache-cpu-share',type=float,default=0.5)
    ap.add_argument('--cpu-only',action='store_true')
    ap.add_argument('--draft-model',default='')
    ap.add_argument('--spec-type',default='')
    ap.add_argument('--spec-draft-n-max',type=int,default=5)
    ap.add_argument('--spec-draft-n-min',type=int,default=2)
    ap.add_argument('--extra-arg',action='append',default=[])
    ap.add_argument('--stop-available-gib',type=float,default=5.0)
    ap.add_argument('--min-e-free-gib',type=float,default=40.0)
    ap.add_argument('--gpu-budget-gib',type=float,default=7.5)
    args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'tmp').mkdir(exist_ok=True)
    env=os.environ.copy();env['TEMP']=str(out/'tmp');env['TMP']=str(out/'tmp')
    cmd=[args.server,'-m',args.model,'--host','127.0.0.1','--port',str(args.port),'-c',str(args.ctx),'-t',str(args.threads),'--no-webui','--log-disable']
    cmd+=['-ngl','0' if args.cpu_only else args.gpu_layers]
    if not args.cpu_only:
        cmd+=['-cmoe']
        if args.moe_cache_mib>0:cmd+=['--moe-cache-mib',str(args.moe_cache_mib),'--moe-cache-cpu-share',str(args.moe_cache_cpu_share)]
    if args.draft_model:cmd+=['--spec-draft-model',args.draft_model]
    if args.spec_type:cmd+=['--spec-type',args.spec_type,'--spec-draft-n-max',str(args.spec_draft_n_max),'--spec-draft-n-min',str(args.spec_draft_n_min)]
    cmd+=args.extra_arg
    stdout_path=out/(args.label+'_server_stdout.log');stderr_path=out/(args.label+'_server_stderr.log')
    so=stdout_path.open('w',encoding='utf-8',errors='replace');se=stderr_path.open('w',encoding='utf-8',errors='replace')
    proc=subprocess.Popen(cmd,stdout=so,stderr=se,env=env)
    try:
        p=psutil.Process(proc.pid)
        if args.affinity.strip():
            p.cpu_affinity([int(x) for x in args.affinity.split(',') if x.strip()])
    except Exception:
        p=None
    stop_reason='';samples=[];guard_stop=threading.Event()
    io0=psutil.disk_io_counters()
    t0=time.perf_counter()
    def monitor():
        nonlocal stop_reason
        while not guard_stop.is_set() and proc.poll() is None:
            try:
                vm=psutil.virtual_memory();disk=psutil.disk_usage('E:\\')
                row={'elapsed_s':time.perf_counter()-t0,'system_available_bytes':int(vm.available),'system_cache_bytes':cache_bytes(),'e_free_bytes':int(disk.free)}
                if p:
                    try:
                        mi=p.memory_info();row.update({'process_rss_bytes':int(mi.rss),'process_private_bytes':int(getattr(mi,'private',0) or 0),'process_vms_bytes':int(mi.vms)})
                    except Exception:pass
                row['gpu_process_dedicated_bytes']=gpu_dedicated(proc.pid)
                samples.append(row)
                if vm.available < args.stop_available_gib*GIB:
                    stop_reason=f'GUARD_STOP system_available {vm.available/GIB:.2f} GiB < {args.stop_available_gib:.2f} GiB';terminate_tree(proc);break
                if disk.free < args.min_e_free_gib*GIB:
                    stop_reason=f'GUARD_STOP E free {disk.free/GIB:.2f} GiB < {args.min_e_free_gib:.2f} GiB';terminate_tree(proc);break
                if row['gpu_process_dedicated_bytes'] > args.gpu_budget_gib*GIB:
                    stop_reason=f'GUARD_STOP GPU process dedicated {row["gpu_process_dedicated_bytes"]/GIB:.2f} GiB > {args.gpu_budget_gib:.2f} GiB';terminate_tree(proc);break
            except Exception:
                pass
            time.sleep(1.0)
    mon=threading.Thread(target=monitor,daemon=True);mon.start()
    base=f'http://127.0.0.1:{args.port}'
    ready=False;startup_error=''
    deadline=time.time()+420
    while time.time()<deadline and proc.poll() is None and not stop_reason:
        try:
            get_json(base+'/health',timeout=2);ready=True;break
        except Exception:
            time.sleep(1)
    load_seconds=time.perf_counter()-t0
    prompts=[
      'Solve step by step but end with one number: 17*23+19.',
      'Write Python code for a function that returns the nth Fibonacci number.',
      'Explain in English why mixture-of-experts routing can reduce computation.',
      'Ответь по-русски: кратко объясни, чем перплексия отличается от точности.',
      'Odpowiedz po polsku: jakie są zalety kwantyzacji modeli językowych?',
      'A train leaves at 80 km/h and another at 60 km/h toward it from 280 km away. When do they meet?',
      'Write a short SQL query to find duplicate emails in a users table.',
      'Reason carefully: if all bloops are razzies and some razzies are blue, can every bloop be blue?',
      'List three differences between SSD bandwidth and memory bandwidth.'
    ]
    rounds=[]
    if ready:
        for round_name in ['first_after_load','warm_repeat']:
            rr={'round':round_name,'requests':[]}
            for pi,prompt in enumerate(prompts):
                payload={'prompt':prompt,'n_predict':args.tokens,'temperature':0.0,'top_k':1,'seed':4242+pi,'cache_prompt':False,'return_tokens':True}
                tq=time.perf_counter();status=0;body={};err=''
                try:
                    body=post_json(base+'/completion',payload,timeout=900);status=200
                except urllib.error.HTTPError as e:
                    status=e.code;err=e.read().decode('utf-8','replace')[:2000]
                except Exception as e:
                    err=repr(e)
                dt=time.perf_counter()-tq
                toks=body.get('tokens') or []
                text=body.get('content','')
                timings=body.get('timings') or {}
                rr['requests'].append({'index':pi,'status':status,'error':err,'wall_seconds':dt,'token_count':len(toks),'tokens_sha256':hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest() if toks else '', 'content_sha256':hashlib.sha256(text.encode()).hexdigest(),'tokens':toks,'text':text,'timings':timings,'tokens_predicted':body.get('tokens_predicted')})
                if stop_reason:break
            rounds.append(rr)
            if stop_reason:break
    else:
        startup_error='server did not become ready'
    try:
        if proc.poll() is None:
            terminate_tree(proc)
    except Exception:pass
    rc=proc.wait(timeout=30) if proc.poll() is not None else -1
    guard_stop.set();so.close();se.close()
    io1=psutil.disk_io_counters()
    peaks={}
    for key in ['process_rss_bytes','process_private_bytes','process_vms_bytes','gpu_process_dedicated_bytes','system_cache_bytes']:
        peaks[key]=max([s.get(key,0) for s in samples],default=0)
    mins={'system_available_bytes':min([s.get('system_available_bytes',0) for s in samples],default=0),'e_free_bytes':min([s.get('e_free_bytes',0) for s in samples],default=0)}
    with (out/(args.label+'_samples.csv')).open('w',newline='') as f:
        fields=sorted(set().union(*[s.keys() for s in samples])) if samples else ['elapsed_s']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(samples)
    total_final_tokens=sum(r['token_count'] for rr in rounds for r in rr['requests'])
    total_gen_wall=sum(r['wall_seconds'] for rr in rounds for r in rr['requests'])
    summary={'schema':'qwen4boom.guarded-server-bench.v1','status':'DEV_ENVELOPE_DIAGNOSTIC_NOT_FINAL_GATE','label':args.label,'command':cmd,'returncode':rc,'ready':ready,'startup_error':startup_error,'stop_reason':stop_reason,'load_seconds':load_seconds,'rounds':rounds,'totals':{'final_token_count':total_final_tokens,'request_wall_seconds':total_gen_wall,'accepted_output_tokens_per_second_end_to_end_requests':total_final_tokens/total_gen_wall if total_gen_wall else 0},'peaks':peaks,'minimums':mins,'physical_disk_io_delta_system_total_bytes':{'read':io1.read_bytes-io0.read_bytes if io0 and io1 else 0,'write':io1.write_bytes-io0.write_bytes if io0 and io1 else 0},'guard':{'stop_available_gib':args.stop_available_gib,'min_e_free_gib':args.min_e_free_gib,'gpu_budget_gib':args.gpu_budget_gib,'attributable_ram_limit_gib_development':6.0,'attributable_ram_enforcement':'NOT_HARD_ENFORCED stock mmap; process telemetry and system safety only'},'boundary':'DEV ENVELOPE ONLY. Stock Windows process telemetry; disk IO is system total not E-only proof; PCIe traffic unavailable; page/cache attribution is approximate and strict final gates unchanged.'}
    (out/(args.label+'_summary.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'label':args.label,'ready':ready,'stop_reason':stop_reason,'load_seconds':load_seconds,'tokens':total_final_tokens,'wall':total_gen_wall,'peaks':peaks,'summary':str(out/(args.label+'_summary.json'))},indent=2))
    return 0 if ready and not stop_reason else 2
if __name__=='__main__':
    raise SystemExit(main())
