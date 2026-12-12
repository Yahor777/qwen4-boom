#!/usr/bin/env python3
"""Windows llama-server benchmark: repeated >=256-token requests, TTFT, process memory, IO and GPU telemetry."""
import argparse, json, subprocess, time, urllib.request
from pathlib import Path

import psutil


def gpu_dedicated(pid):
    cmd=['powershell.exe','-NoProfile','-Command',"(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Select-Object InstanceName,CookedValue | ConvertTo-Json -Compress"]
    try:
        out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode('utf-8','replace').strip()
        if not out: return 0
        data=json.loads(out)
        if isinstance(data,dict): data=[data]
        vals=[float(x.get('CookedValue') or 0) for x in data if x.get('InstanceName','').startswith(f'pid_{pid}_')]
        return int(max(vals,default=0))
    except Exception:
        return 0


def proc_state(proc):
    try:
        mi=proc.memory_info()
        io=proc.io_counters()
        return {
            'rss_bytes':int(mi.rss),'private_bytes':int(getattr(mi,'private',0) or 0),'vms_bytes':int(mi.vms),
            'io_read_bytes':int(io.read_bytes),'io_write_bytes':int(io.write_bytes),
            'gpu_dedicated_bytes':gpu_dedicated(proc.pid),
        }
    except Exception:
        return {}


def physical_disk_read_bytes(model_path):
    try:
        counters=psutil.disk_io_counters(perdisk=True)
        drive=Path(model_path).drive.rstrip('\\:')
        disk_no=None
        if drive:
            cmd=['powershell.exe','-NoProfile','-Command',f"(Get-Partition -DriveLetter {drive} | Get-Disk).Number"]
            out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode('utf-8','replace').strip()
            disk_no=int(out)
        key=f'PhysicalDrive{disk_no}' if disk_no is not None else None
        if key in counters:
            return {'key':key,'read_bytes':int(counters[key].read_bytes)}
        return {'key':'all_physical_drives','read_bytes':sum(int(x.read_bytes) for x in counters.values())}
    except Exception:
        return {'key':'unavailable','read_bytes':0}


def wait_health(base,proc,timeout):
    t0=time.perf_counter()
    while time.perf_counter()-t0<timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited rc={proc.returncode}')
        try:
            with urllib.request.urlopen(base+'/health',timeout=2) as r:
                if r.status==200: return time.perf_counter()-t0
        except Exception:
            time.sleep(.3)
    raise TimeoutError('server startup timeout')


def stream_completion(base,prompt,max_tokens,timeout):
    payload={
        'messages':[{'role':'user','content':prompt}],
        'temperature':0.0,'top_k':1,'max_tokens':max_tokens,'stream':True,
        'stream_options':{'include_usage':True},'cache_prompt':False,
        'chat_template_kwargs':{'enable_thinking':False},
    }
    req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    t0=time.perf_counter(); ttft=None; pieces=[]; usage={}; timings={}; finish=None
    with urllib.request.urlopen(req,timeout=timeout) as r:
        for raw in r:
            line=raw.decode('utf-8','replace').strip()
            if not line.startswith('data:'): continue
            data=line[5:].strip()
            if data=='[DONE]': break
            try: obj=json.loads(data)
            except json.JSONDecodeError: continue
            if obj.get('usage'): usage=obj['usage']
            if obj.get('timings'): timings=obj['timings']
            for ch in obj.get('choices') or []:
                piece=(ch.get('delta') or {}).get('content')
                if piece:
                    if ttft is None: ttft=time.perf_counter()-t0
                    pieces.append(piece)
                if ch.get('finish_reason'): finish=ch['finish_reason']
    wall=time.perf_counter()-t0
    completion=int(usage.get('completion_tokens') or 0)
    import hashlib
    return {
        'wall_seconds':wall,'ttft_seconds':ttft,'completion_tokens':completion,
        'prompt_tokens':int(usage.get('prompt_tokens') or 0),
        'accepted_output_tokens_per_second':completion/wall if wall and completion else None,
        'accepted_output_tokens_per_second_after_ttft':completion/(wall-ttft) if ttft and wall>ttft and completion else None,
        'finish_reason':finish,'server_timings':timings,
        'content_sha256':hashlib.sha256(''.join(pieces).encode()).hexdigest(),
        'content_chars':len(''.join(pieces)),
    }


def mean(xs):
    xs=[x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server-exe',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--mmproj')
    ap.add_argument('--port',type=int,default=9971)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--affinity',default='0,1,2,3')
    ap.add_argument('--context',type=int,default=2048)
    ap.add_argument('--parallel',type=int,default=1)
    ap.add_argument('--max-tokens',type=int,default=256)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--gpu-layers',default='99')
    ap.add_argument('--moe-cache-mib',type=int,default=0)
    ap.add_argument('--moe-cache-cpu-share',type=float,default=0.0)
    ap.add_argument('--cpu-only',action='store_true')
    ap.add_argument('--load-mode',default='mmap',choices=['mmap','dio','direct_io'])
    ap.add_argument('--startup-timeout',type=float,default=900)
    ap.add_argument('--request-timeout',type=float,default=1800)
    ap.add_argument('--extra-server-arg',action='append',default=[])
    args=ap.parse_args()

    tasks=[
        {'name':'code_python','prompt':'Write a complete Python program that parses a small arithmetic expression language, evaluates it, and includes concise comments explaining the parser. Continue until the implementation is complete.'},
        {'name':'russian_explanation','prompt':'Подробно объясни на русском языке, как работает спекулятивное декодирование в больших языковых моделях, какие ошибки методологии измерения встречаются и как проверить реальное ускорение. Напиши развернутый технический ответ.'},
        {'name':'math_reasoning','prompt':'Solve and explain step by step: a storage system reads expert weights from SSD while a model generates tokens. Derive a simple performance model, give numerical examples, and discuss cache misses, bandwidth and latency. Be detailed.'},
    ]
    cmd=[args.server_exe,'-m',args.model,'-c',str(args.context),'--host','127.0.0.1','--port',str(args.port),
         '--parallel',str(args.parallel),'--cont-batching','--jinja','-t',str(args.threads),'-ngl','0' if args.cpu_only else args.gpu_layers,
         '--lazy-mode','on','--load-mode','dio' if args.load_mode=='direct_io' else args.load_mode,'--reasoning','off']
    if args.mmproj: cmd += ['--mmproj',args.mmproj]
    if not args.cpu_only:
        cmd += ['-cmoe']
        if args.moe_cache_mib>0: cmd += ['--moe-cache-mib',str(args.moe_cache_mib),'--moe-cache-cpu-share',str(args.moe_cache_cpu_share)]
    cmd += list(args.extra_server_arg)
    log_path=Path(args.output+'.server.log')
    with log_path.open('wb') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    psproc=psutil.Process(proc.pid)
    if args.affinity.strip():
        try: psproc.cpu_affinity([int(x) for x in args.affinity.split(',') if x.strip()])
        except Exception: pass
    base=f'http://127.0.0.1:{args.port}'
    try:
        startup=wait_health(base,proc,args.startup_timeout)
        initial=proc_state(psproc)
        disk_initial=physical_disk_read_bytes(args.model)
        peak={'rss_bytes':initial.get('rss_bytes',0),'private_bytes':initial.get('private_bytes',0),'gpu_dedicated_bytes':initial.get('gpu_dedicated_bytes',0)}
        measurements=[]
        for task in tasks:
            for rep in range(args.repeats):
                before=proc_state(psproc)
                disk_before=physical_disk_read_bytes(args.model)
                r=stream_completion(base,task['prompt'],args.max_tokens,args.request_timeout)
                after=proc_state(psproc)
                disk_after=physical_disk_read_bytes(args.model)
                for k in peak:
                    peak[k]=max(peak[k],after.get(k,0))
                r.update({'task':task['name'],'repeat':rep,
                          'process_io_read_bytes_delta':after.get('io_read_bytes',0)-before.get('io_read_bytes',0),
                          'physical_disk_read_bytes_delta':disk_after['read_bytes']-disk_before['read_bytes'],
                          'physical_disk_counter':disk_after['key'],
                          'process_rss_after_bytes':after.get('rss_bytes',0),
                          'process_gpu_dedicated_after_bytes':after.get('gpu_dedicated_bytes',0)})
                measurements.append(r)
        final=proc_state(psproc)
        disk_final=physical_disk_read_bytes(args.model)
        valid=[m for m in measurements if m['completion_tokens']>=args.max_tokens]
        reads=[m['process_io_read_bytes_delta'] for m in valid]
        disk_reads=[m['physical_disk_read_bytes_delta'] for m in valid]
        out={
            'schema':'qwen4boom.windows-server-speed-benchmark.v1',
            'status':'PASS' if len(valid)==len(measurements) else 'INCOMPLETE',
            'model':args.model,'server_cmd':cmd,'startup_seconds':startup,'threads':args.threads,
            'affinity_logical_processors':args.affinity,'context':args.context,'parallel':args.parallel,
            'max_tokens':args.max_tokens,'repeats':args.repeats,
            'process_initial':initial,'process_final':final,'process_peak_observed':peak,
            'physical_disk_initial':disk_initial,'physical_disk_final':disk_final,
            'summary':{
                'requests':len(measurements),'valid_256plus':len(valid),
                'end_to_end_tps_mean':mean(m['accepted_output_tokens_per_second'] for m in valid),
                'end_to_end_tps_min':min((m['accepted_output_tokens_per_second'] for m in valid),default=None),
                'decode_after_ttft_tps_mean':mean(m['accepted_output_tokens_per_second_after_ttft'] for m in valid),
                'server_prompt_tps_mean':mean(m.get('server_timings',{}).get('prompt_per_second') for m in valid),
                'server_predicted_tps_mean':mean(m.get('server_timings',{}).get('predicted_per_second') for m in valid),
                'ttft_seconds_mean':mean(m['ttft_seconds'] for m in valid),
                'process_io_read_bytes_mean_per_request':mean(reads),
                'process_io_read_bytes_max_per_request':max(reads) if reads else None,
                'physical_disk_read_bytes_mean_per_request':mean(disk_reads),
                'physical_disk_read_bytes_max_per_request':max(disk_reads) if disk_reads else None,
                'physical_disk_read_bytes_total_delta':disk_final['read_bytes']-disk_initial['read_bytes'],
            },
            'measurements':measurements,
            'boundary':'Windows RX570 target evidence when run on the target. Process IO is process-attributed and misses mmap/page-cache traffic. Physical-disk counters measure whole-device reads on the model disk, including unrelated background traffic, so they are an upper-bound workload signal rather than exact process attribution. Accepted output tokens count final completion tokens only.'
        }
        Path(args.output).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps(out['summary'],indent=2))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=5)

if __name__=='__main__':
    main()
