#!/usr/bin/env python3
"""Measured llama-server speed harness: >=256-token completions, repeats, TTFT, memory and storage reads."""
import argparse,ctypes,json,os,subprocess,time,urllib.request,urllib.error
from pathlib import Path


def drop_file_cache(path):
    try:
        libc=ctypes.CDLL(None,use_errno=True)
        fd=os.open(path,os.O_RDONLY)
        try:
            rc=libc.posix_fadvise(fd,0,0,4)  # POSIX_FADV_DONTNEED
        finally:
            os.close(fd)
        return {'path':path,'posix_fadvise_rc':rc,'errno':ctypes.get_errno() if rc else 0}
    except Exception as e:
        return {'path':path,'error':str(e)}

def read_pid_io(pid):
    out={}
    try:
        for line in open(f'/proc/{pid}/io'):
            k,v=line.split(':',1)
            out[k.strip()]=int(v.strip())
    except Exception:
        pass
    return out

def read_pid_status(pid):
    out={}
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith(('VmRSS:','VmHWM:','RssAnon:','RssFile:','VmSwap:')):
                out[line.split(':')[0]]=int(line.split()[1])*1024
    except Exception:
        pass
    return out

def wait_health(base,proc,timeout):
    t0=time.perf_counter()
    while time.perf_counter()-t0<timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited rc={proc.returncode}')
        try:
            with urllib.request.urlopen(base+'/health',timeout=2) as r:
                if r.status==200:
                    return time.perf_counter()-t0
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
    t0=time.perf_counter(); ttft=None; content=[]; usage={}; finish=None; timings={}
    with urllib.request.urlopen(req,timeout=timeout) as r:
        for raw in r:
            line=raw.decode('utf8','replace').strip()
            if not line.startswith('data:'):
                continue
            data=line[5:].strip()
            if data=='[DONE]':
                break
            obj=json.loads(data)
            if obj.get("error") or usage:
                raise ValueError("error or extra event after final usage")
            if obj.get("usage") is not None:
                usage = obj["usage"]
                if not isinstance(usage, dict) or "completion_tokens" not in usage:
                    raise ValueError("missing completion_tokens")
            if obj.get('timings'): timings=obj['timings']
            for ch in obj.get('choices') or []:
                delta=ch.get('delta') or {}
                piece=delta.get('content')
                if piece:
                    if ttft is None: ttft=time.perf_counter()-t0
                    content.append(piece)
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
    if "predicted_n" in timings:
        predicted = timings["predicted_n"]
        if type(predicted) is not int or predicted != completion:
            raise ValueError("completion count disagrees with server timings")
    return {
      'wall_seconds':wall,'ttft_seconds':ttft,'completion_tokens':completion,'prompt_tokens':prompt_tokens,
      'accepted_output_tokens_per_second':completion/wall if wall and completion else None,
      'decode_seconds_after_ttft':(wall-ttft) if ttft is not None else None,
      # The first visible SSE chunk may contain multiple tokens. Usage covers the entire stream.
      'accepted_output_tokens_per_second_after_ttft':None,
      'finish_reason':finish,'server_timings':timings,'content_sha256':__import__('hashlib').sha256(''.join(content).encode()).hexdigest(),
      'content_chars':len(''.join(content)),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server-exe',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--port',type=int,default=9971)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--context',type=int,default=2048)
    ap.add_argument('--max-tokens',type=int,default=256)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--startup-timeout',type=float,default=600)
    ap.add_argument('--request-timeout',type=float,default=1200)
    ap.add_argument('--draft-model')
    ap.add_argument('--integrated-mtp',action='store_true')
    ap.add_argument('--spec-p-min',type=float)
    ap.add_argument('--spec-n-max',type=int,default=3)
    ap.add_argument('--extra-server-arg',action='append',default=[])
    ap.add_argument('--no-drop-model-cache',action='store_true')
    args=ap.parse_args()
    if args.repeats <= 0 or args.max_tokens <= 0:
        ap.error("repeats and max-tokens must be positive")

    tasks=[
      {'name':'code_python','prompt':'Write a complete Python program that parses a small arithmetic expression language, evaluates it, and includes concise comments explaining the parser. Continue until the implementation is complete.'},
      {'name':'russian_explanation','prompt':'Подробно объясни на русском языке, как работает спекулятивное декодирование в больших языковых моделях, какие ошибки методологии измерения встречаются и как проверить реальное ускорение. Напиши развернутый технический ответ.'},
      {'name':'math_reasoning','prompt':'Solve and explain step by step: a storage system reads expert weights from SSD while a model generates tokens. Derive a simple performance model, give numerical examples, and discuss cache misses, bandwidth and latency. Be detailed.'},
    ]
    cache_drops=[] if args.no_drop_model_cache else [drop_file_cache(args.model)] + ([drop_file_cache(args.draft_model)] if args.draft_model else [])
    cmd=[args.server_exe,'-m',args.model,'-c',str(args.context),'--host','127.0.0.1','--port',str(args.port),
         '--parallel','1','--cont-batching','--jinja','-t',str(args.threads),'-ngl','0','--lazy-mode','on','--load-mode','mmap','--reasoning','off']
    if args.draft_model or args.integrated_mtp:
        if args.draft_model:
            cmd += ['-md',args.draft_model]
        cmd += ['--spec-type','draft-mtp','--spec-draft-n-max',str(args.spec_n_max)]
        if args.spec_p_min is not None: cmd += ['--spec-draft-p-min',str(args.spec_p_min)]
    cmd += list(args.extra_server_arg)
    log_path=Path(args.output+'.server.log')
    log=open(log_path,'wb')
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    base=f'http://127.0.0.1:{args.port}'
    try:
        startup=wait_health(base,proc,args.startup_timeout)
        io0=read_pid_io(proc.pid); st0=read_pid_status(proc.pid)
        measurements=[]
        for task in tasks:
            for rep in range(args.repeats):
                before=read_pid_io(proc.pid)
                r=stream_completion(base,task['prompt'],args.max_tokens,args.request_timeout)
                after=read_pid_io(proc.pid)
                r.update({'task':task['name'],'repeat':rep,
                          'process_read_bytes_delta':after.get('read_bytes',0)-before.get('read_bytes',0),
                          'process_rchar_delta':after.get('rchar',0)-before.get('rchar',0)})
                measurements.append(r)
        st1=read_pid_status(proc.pid); io1=read_pid_io(proc.pid)
        valid=[m for m in measurements if m['completion_tokens']==args.max_tokens
               and m['finish_reason'] in ('length','stop') and m['content_chars'] > 0]
        speeds=[m['accepted_output_tokens_per_second'] for m in valid]
        dec=[m['accepted_output_tokens_per_second_after_ttft'] for m in valid if m['accepted_output_tokens_per_second_after_ttft']]
        pp=[m['server_timings'].get('prompt_per_second') for m in valid if m.get('server_timings',{}).get('prompt_per_second')]
        tg=[m['server_timings'].get('predicted_per_second') for m in valid if m.get('server_timings',{}).get('predicted_per_second')]
        ttfts=[m['ttft_seconds'] for m in valid if m.get('ttft_seconds')]
        reads=[m['process_read_bytes_delta'] for m in valid]
        dn=sum(m['server_timings'].get('draft_n',0) for m in valid)
        da=sum(m['server_timings'].get('draft_n_accepted',0) for m in valid)
        out={
          'schema':'qwen4boom.server-speed-benchmark.v1','status':'PASS' if len(valid)==len(measurements) else 'INCOMPLETE',
          'model':args.model,'draft_model':args.draft_model,'integrated_mtp':args.integrated_mtp,'spec_p_min':args.spec_p_min,'threads':args.threads,
          'context':args.context,'max_tokens':args.max_tokens,'repeats':args.repeats,'startup_seconds':startup,
          'server_cmd':cmd,'cache_drops':cache_drops,'memory_status_initial':st0,'memory_status_final':st1,
          'process_io_initial':io0,'process_io_final':io1,
          'summary':{
            'requests':len(measurements),'valid_256plus':sum(m['completion_tokens'] >= 256 for m in valid),
            'end_to_end_tps_mean':sum(speeds)/len(speeds) if speeds else None,
            'end_to_end_tps_min':min(speeds) if speeds else None,
            'decode_after_ttft_tps_mean':sum(dec)/len(dec) if dec else None,
            'server_prompt_tps_mean':sum(pp)/len(pp) if pp else None,
            'server_predicted_tps_mean':sum(tg)/len(tg) if tg else None,
            'ttft_seconds_mean':sum(ttfts)/len(ttfts) if ttfts else None,
            'process_read_bytes_mean_per_request':sum(reads)/len(reads) if reads else None,
            'process_read_bytes_max_per_request':max(reads) if reads else None,
            'draft_tokens_total':dn if dn else 0,
            'draft_accepted_total':da if dn else 0,
            'draft_acceptance_rate':da/dn if dn else None,
          },
          'measurements':measurements,
          'notes':'Linux parent-process evidence, not Windows/RX570. accepted tokens are final completion tokens only; rejected drafts are never counted. process read_bytes is storage-attributed read traffic where the kernel attributes mmap/page-in I/O to the server process; rchar includes cache reads.'
        }
        Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(out['summary'],indent=2))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=5)
        log.close()
if __name__=='__main__': main()
