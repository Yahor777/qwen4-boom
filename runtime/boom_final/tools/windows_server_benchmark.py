#!/usr/bin/env python3
"""Windows llama-server benchmark: repeated >=256-token requests, TTFT, process memory, IO and GPU telemetry."""
import argparse, json, os, subprocess, time, urllib.request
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
        counters=psutil.disk_io_counters(perdisk=True, nowrap=False)
        drive=Path(model_path).resolve().drive.rstrip('\\:')
        disk_no=None
        if drive:
            cmd=['powershell.exe','-NoProfile','-Command',f"(Get-Partition -DriveLetter {drive} | Get-Disk).Number"]
            out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode('utf-8','replace').strip()
            disk_no=int(out)
        key=f'PhysicalDrive{disk_no}' if disk_no is not None else None
        if not counters:
            raise RuntimeError("missing disk counters")
        if key is not None and key not in counters:
            raise RuntimeError(f"missing disk counter {key}")
        devices = [counters[key]] if key else list(counters.values())
        if any(min(device.read_bytes, device.write_bytes) < 0 for device in devices):
            raise RuntimeError("negative disk counter")
        return {'key':key or 'all_physical_drives:' + ','.join(sorted(counters)),
                'read_bytes':sum(int(x.read_bytes) for x in devices),
                'write_bytes':sum(int(x.write_bytes) for x in devices)}
    except Exception as exc:
        raise RuntimeError("physical disk telemetry unavailable") from exc


def disk_delta(before, after):
    if before['key'] != after['key']:
        raise ValueError("disk counter identity changed")
    reads = after['read_bytes'] - before['read_bytes']
    writes = after['write_bytes'] - before['write_bytes']
    if min(reads, writes) < 0:
        raise ValueError("disk counters decreased")
    return reads, writes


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
            obj=json.loads(data)
            if obj.get("error") or usage:
                raise ValueError("error or extra event after final usage")
            if obj.get("usage") is not None:
                usage = obj["usage"]
                if not isinstance(usage, dict) or "completion_tokens" not in usage:
                    raise ValueError("missing completion_tokens")
            if obj.get('timings'): timings=obj['timings']
            for ch in obj.get('choices') or []:
                piece=(ch.get('delta') or {}).get('content')
                if piece:
                    if ttft is None: ttft=time.perf_counter()-t0
                    pieces.append(piece)
                if ch.get('finish_reason'): finish=ch['finish_reason']
        else:
            raise ValueError("stream closed before [DONE]")
    wall=time.perf_counter()-t0
    completion=usage.get('completion_tokens')
    if type(completion) is not int or not 0 <= completion <= max_tokens:
        raise ValueError("invalid completion_tokens")
    prompt_tokens = usage.get("prompt_tokens", 0)
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError("invalid prompt_tokens")
    server_decode_tps = None
    if "predicted_n" in timings:
        predicted = timings["predicted_n"]
        if type(predicted) is not int or predicted != completion:
            raise ValueError("completion count disagrees with server timings")
        predicted_ms = timings.get("predicted_ms")
        if type(predicted_ms) in (int, float) and predicted_ms > 0 and completion:
            server_decode_tps = completion/(predicted_ms/1000.0)
            reported = timings.get("predicted_per_second")
            if type(reported) in (int, float) and abs(reported - server_decode_tps) > max(0.01, 0.05*server_decode_tps):
                raise ValueError("server decode timing fields disagree")
    import hashlib
    end_to_end_tps = completion/wall if wall and completion else None
    return {
        'wall_seconds':wall,'ttft_seconds':ttft,'completion_tokens':completion,
        'prompt_tokens':prompt_tokens,
        # Backward-compatible end-to-end rate: includes prompt processing and transport wait.
        'accepted_output_tokens_per_second':end_to_end_tps,
        'accepted_output_tokens_per_second_end_to_end':end_to_end_tps,
        # Server decode rate matching llama.cpp predicted_per_second; use this for decode critical-path comparison.
        'accepted_output_tokens_per_second_server_decode':server_decode_tps,
        # The first visible SSE chunk may contain multiple tokens. Usage covers the entire stream.
        'accepted_output_tokens_per_second_after_ttft':None,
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
    ap.add_argument('--draft-model')
    ap.add_argument('--spec-type',default='draft-dflash2')
    ap.add_argument('--spec-draft-n-max',type=int,default=4)
    ap.add_argument('--spec-draft-n-min',type=int,default=1)
    ap.add_argument('--spec-draft-ngl')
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
    ap.add_argument('--stream-experts',action='store_true')
    ap.add_argument('--batch',type=int,default=512)
    ap.add_argument('--micro-batch',type=int,default=512)
    ap.add_argument('--cache-type-k',default='f16')
    ap.add_argument('--cache-type-v',default='f16')
    ap.add_argument('--io-max-bps',type=int,default=0)
    ap.add_argument('--io-stage-bytes',type=int,default=0)
    ap.add_argument('--io-rate-ledger')
    ap.add_argument('--startup-timeout',type=float,default=900)
    ap.add_argument('--request-timeout',type=float,default=1800)
    ap.add_argument('--extra-server-arg',action='append',default=[])
    args=ap.parse_args()
    if args.repeats <= 0 or args.max_tokens <= 0:
        ap.error("repeats and max-tokens must be positive")

    tasks=[
        {'name':'code_python','prompt':'Write a complete Python program that parses a small arithmetic expression language, evaluates it, and includes concise comments explaining the parser. Continue until the implementation is complete.'},
        {'name':'russian_explanation','prompt':'Подробно объясни на русском языке, как работает спекулятивное декодирование в больших языковых моделях, какие ошибки методологии измерения встречаются и как проверить реальное ускорение. Напиши развернутый технический ответ.'},
        {'name':'math_reasoning','prompt':'Solve and explain step by step: a storage system reads expert weights from SSD while a model generates tokens. Derive a simple performance model, give numerical examples, and discuss cache misses, bandwidth and latency. Be detailed.'},
    ]
    if args.stream_experts:
        if args.cpu_only or args.load_mode not in ('dio','direct_io'):
            raise SystemExit('--stream-experts requires GPU mode and --load-mode dio')
        if args.moe_cache_mib <= 0:
            raise SystemExit('--stream-experts requires --moe-cache-mib > 0')
        os.environ['LLAMA_BOOM_STREAM_EXPERTS'] = '1'
        os.environ['LLAMA_BOOM_IO_FAIL_CLOSED'] = '1'
    if args.io_max_bps > 0:
        os.environ['LLAMA_BOOM_IO_MAX_BPS'] = str(args.io_max_bps)
    if args.io_stage_bytes > 0:
        os.environ['LLAMA_BOOM_IO_STAGE_BYTES'] = str(args.io_stage_bytes)
    if args.io_rate_ledger:
        os.environ['LLAMA_BOOM_IO_RATE_LEDGER'] = args.io_rate_ledger

    cmd=[args.server_exe,'-m',args.model,'-c',str(args.context),'--host','127.0.0.1','--port',str(args.port),
         '--parallel',str(args.parallel),'--cont-batching','--jinja','-t',str(args.threads),'-ngl','0' if args.cpu_only else args.gpu_layers,
         '--lazy-mode','on','--load-mode','dio' if args.load_mode=='direct_io' else args.load_mode,'--reasoning','off',
         '-b',str(args.batch),'-ub',str(args.micro_batch),'-ctk',args.cache_type_k,'-ctv',args.cache_type_v,'--fit','off','--no-webui']
    if args.mmproj: cmd += ['--mmproj',args.mmproj]
    if args.draft_model:
        cmd += ['--spec-draft-model',args.draft_model,'--spec-type',args.spec_type,
                '--spec-draft-n-max',str(args.spec_draft_n_max),'--spec-draft-n-min',str(args.spec_draft_n_min)]
        if args.spec_draft_ngl is not None: cmd += ['--spec-draft-ngl',str(args.spec_draft_ngl)]
    if not args.cpu_only:
        if not args.stream_experts:
            cmd += ['-cmoe']
        if args.moe_cache_mib>0: cmd += ['--moe-cache-mib',str(args.moe_cache_mib),'--moe-cache-cpu-share',str(args.moe_cache_cpu_share)]
    cmd += list(args.extra_server_arg)
    log_path=Path(args.output+'.server.log')
    with log_path.open('wb') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    base=f'http://127.0.0.1:{args.port}'
    try:
        psproc=psutil.Process(proc.pid)
        if args.affinity.strip():
            cpus = [int(x) for x in args.affinity.split(',')]
            psproc.cpu_affinity(cpus)
            if set(psproc.cpu_affinity()) != set(cpus):
                raise RuntimeError("CPU affinity mismatch")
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
                disk_read, disk_write = disk_delta(disk_before, disk_after)
                for k in peak:
                    peak[k]=max(peak[k],after.get(k,0))
                r.update({'task':task['name'],'repeat':rep,
                          'process_io_read_bytes_delta':after.get('io_read_bytes',0)-before.get('io_read_bytes',0),
                          'physical_disk_read_bytes_delta':disk_read,
                          'physical_disk_write_bytes_delta':disk_write,
                          'physical_disk_combined_bytes_delta':disk_read + disk_write,
                          'physical_disk_counter':disk_after['key'],
                          'process_rss_after_bytes':after.get('rss_bytes',0),
                          'process_gpu_dedicated_after_bytes':after.get('gpu_dedicated_bytes',0)})
                measurements.append(r)
        final=proc_state(psproc)
        disk_final=physical_disk_read_bytes(args.model)
        total_read, total_write = disk_delta(disk_initial, disk_final)
        valid=[m for m in measurements if m['completion_tokens']==args.max_tokens
               and m['finish_reason'] in ('length','stop') and m['content_chars'] > 0]
        reads=[m['process_io_read_bytes_delta'] for m in valid]
        disk_reads=[m['physical_disk_read_bytes_delta'] for m in valid]
        out={
            'schema':'qwen4boom.windows-server-speed-benchmark.v1',
            'status':'PASS' if len(valid)==len(measurements) else 'INCOMPLETE',
            'model':args.model,'server_cmd':cmd,'startup_seconds':startup,'threads':args.threads,'stream_experts':bool(args.stream_experts),'io_max_bps':args.io_max_bps,'io_stage_bytes':args.io_stage_bytes,
            'affinity_logical_processors':args.affinity,'context':args.context,'parallel':args.parallel,
            'max_tokens':args.max_tokens,'repeats':args.repeats,
            'process_initial':initial,'process_final':final,'process_peak_observed':peak,
            'physical_disk_initial':disk_initial,'physical_disk_final':disk_final,
            'summary':{
                'requests':len(measurements),'valid_256plus':sum(m['completion_tokens'] >= 256 for m in valid),
                'end_to_end_tps_mean':mean(m['accepted_output_tokens_per_second'] for m in valid),
                'end_to_end_tps_min':min((m['accepted_output_tokens_per_second'] for m in valid),default=None),
                'decode_after_ttft_tps_mean':mean(m['accepted_output_tokens_per_second_after_ttft'] for m in valid),
                'server_prompt_tps_mean':mean(m.get('server_timings',{}).get('prompt_per_second') for m in valid),
                'server_predicted_tps_mean':mean(m.get('server_timings',{}).get('predicted_per_second') for m in valid),
                'draft_n_total':sum(int(m.get('server_timings',{}).get('draft_n') or 0) for m in valid),
                'draft_n_accepted_total':sum(int(m.get('server_timings',{}).get('draft_n_accepted') or 0) for m in valid),
                'ttft_seconds_mean':mean(m['ttft_seconds'] for m in valid),
                'process_io_read_bytes_mean_per_request':mean(reads),
                'process_io_read_bytes_max_per_request':max(reads) if reads else None,
                'physical_disk_read_bytes_mean_per_request':mean(disk_reads),
                'physical_disk_read_bytes_max_per_request':max(disk_reads) if disk_reads else None,
                'physical_disk_read_bytes_total_delta':total_read,
                'physical_disk_write_bytes_total_delta':total_write,
                'physical_disk_combined_bytes_total_delta':total_read + total_write,
            },
            'measurements':measurements,
            'boundary':'PASS covers completion accounting only. Process IO misses mmap/page-cache traffic. Physical counters cover whole-device reads and writes, including background activity and sampling overhead. GPU snapshots can miss peaks and return zero for unavailable counters.'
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
