import csv, json, os, subprocess, sys, time, urllib.request, urllib.error
import psutil

outdir = r'E:\qwen4-boom-assistant\stream_smoke19_warm'
label = 'server_warm_b2_cache1024'
port = 18991
server_exe = 'E:/qwen4-boom-llama.cpp-build-stream-avx2/bin/Release/llama-server.exe'
model = 'E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'

env = os.environ.copy()
env.update({
 'LLAMA_BOOM_STREAM_EXPERTS':'1',
 'LLAMA_BOOM_IO_LEDGER':outdir+'/io_ledger.json',
 'LLAMA_BOOM_STREAM_STATS':'1',
 'LLAMA_BOOM_STREAM_EXPERT_STAGE_MIB':'64',
 'LLAMA_MOE_CACHE_TRACE':outdir+'/moe_cache_trace.mct',
 'GGML_CPU_REPACK_BATCH_INVARIANT':'1',
 'GGML_CPU_DISABLE_TILED_MM':'1',
 'GGML_CPU_DISABLE_TILED_MMID':'1',
 'GGML_CPU_DISABLE_LLAMAFILE':'1',
 'GGML_CPU_FA_FIXED_SPLIT':'1',
})
cmd = [r'E:\qwen4-boom-assistant\windows_resource_guard.py',
 '--output-dir',outdir,'--label',label,
 '--estimated-rss-bytes',str(2*1024**3),'--max-rss-bytes',str(2*1024**3),
 '--use-windows-job','--windows-job-memory-bytes',str(8*1024**3),
 '--min-system-available-bytes',str(5*1024**3),'--min-disk-free-bytes',str(40*1024**3),
 '--physical-disk-instance','2 E:','--max-physical-disk-bps',str(3*1024**3),
 '--wall-limit-s','180','--affinity','0,1,2,3','--keep-created-files','--',
 server_exe,'-m',model,'--host','127.0.0.1','--port',str(port),
 '-c','512','-b','2','-ub','2','-t','4','-ngl','all','--fit','off',
 '--load-mode','dio','--lazy-mode','on','--moe-cache-mib','1024','--parallel','1','--no-webui','-v']

def post(payload):
    data=json.dumps(payload).encode()
    req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as r:
        return json.loads(r.read().decode())

def find_server():
    matches=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        try:
            cmdline=' '.join(p.info.get('cmdline') or [])
            if server_exe.lower() in cmdline.lower() and f'--port {port}' in cmdline.lower():
                matches.append(p)
        except Exception:
            pass
    return matches[0] if matches else None

result={'schema':'qwen4boom.windows-stream-warm-diagnostic.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'port':port,'guard_command':cmd,'requests':[],'errors':[]}
proc=subprocess.Popen([sys.executable]+cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
server=None
try:
    deadline=time.time()+60
    ready=False
    while time.time()<deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'guard exited before readiness rc={proc.returncode}')
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read()
            ready=True
            break
        except Exception:
            time.sleep(0.5)
    if not ready:
        raise RuntimeError('server not ready within 60s')
    time.sleep(1.0)
    server=find_server()
    if server is None:
        raise RuntimeError('could not identify owned llama-server process')
    result['server_pid']=server.pid
    tests=[
      {'name':'cold_prime','prompt':'2+2=','seed':101},
      {'name':'warm_second','prompt':'Write one concise sentence about entropy.','seed':102},
    ]
    for item in tests:
        io0=server.io_counters().read_bytes
        t0=time.time()
        body=post({'prompt':item['prompt'],'n_predict':32,'temperature':0,'top_k':1,'seed':item['seed'],'cache_prompt':False,'return_tokens':True})
        wall=time.time()-t0
        io1=server.io_counters().read_bytes
        tokens=body.get('tokens') or []
        result['requests'].append({
          'name':item['name'],'prompt':item['prompt'],'wall_seconds':wall,
          'process_read_delta_bytes':io1-io0,
          'content':body.get('content'), 'n_tokens':len(tokens), 'token_hash':__import__('hashlib').sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),
          'timings':body.get('timings'), 'truncated':body.get('truncated'), 'stopped_eos':body.get('stopped_eos'), 'stopped_limit':body.get('stopped_limit')
        })
finally:
    if server is not None and server.is_running():
        try: server.terminate()
        except Exception: pass
        try: server.wait(10)
        except Exception:
            try: server.kill()
            except Exception: pass
    try:
        out,err=proc.communicate(timeout=25)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try: out,err=proc.communicate(timeout=10)
        except Exception: out,err='',''
    result['guard_stdout']=out
    result['guard_stderr']=err
    result['guard_returncode']=proc.returncode

with open(outdir+'/warm_requests.json','w') as f:
    json.dump(result,f,indent=2)
print(json.dumps({'requests':[{k:r.get(k) for k in ['name','wall_seconds','process_read_delta_bytes','n_tokens','timings']} for r in result['requests']],'errors':result['errors'],'guard_returncode':result.get('guard_returncode')},indent=2))
