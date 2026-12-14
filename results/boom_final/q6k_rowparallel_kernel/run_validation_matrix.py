#!/usr/bin/env python3
import hashlib, json, os, shutil, subprocess, threading, time
from pathlib import Path

ROOT=Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/q6k_rowparallel_kernel')
BIN=Path('/home/ubuntu/llama-pr65-check/build-vulkan/bin')
LIB=BIN/'libggml-vulkan.so.1.1.1'
BASE=Path('/tmp/q6k_mmtest/baseline_bin/libggml-vulkan.so.1.1.1')
VAR=Path('/tmp/q6k_mmtest/rowparallel_bin/libggml-vulkan.so.1.1.1')
MODEL=Path('/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf')

PROMPTS={
 'math':'2+2=',
 'code':'Write a Python function that returns the nth Fibonacci number.\n',
 'ru':'Напиши короткое объяснение квантования нейронных сетей.\n',
 'en':'Explain memory bandwidth in one paragraph.\n',
}

def env(perf=False):
    e=os.environ.copy()
    e['LD_LIBRARY_PATH']=str(BIN)
    e.update({
      'GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1',
      'GGML_VK_DISABLE_F16':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1',
    })
    if perf: e['GGML_VK_PERF_LOGGER']='1'
    return e

def set_lib(path):
    shutil.copyfile(path, LIB)

def run_completion(prompt, n, outbase, perf=False):
    cmd=[str(BIN/'llama-completion'),'-m',str(MODEL),'-c','512','-b','8','-ub','8','-ngl','all','-t','4',
         '--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','1.0',
         '--fit','off','-p',prompt,'-n',str(n),'--no-warmup','-no-cnv','--simple-io','--temp','0','--seed','42']
    t0=time.time()
    with open(str(outbase)+'.stdout','wb') as fo, open(str(outbase)+'.stderr','wb') as fe:
        r=subprocess.run(cmd,cwd=BIN,env=env(perf),stdout=fo,stderr=fe,timeout=120)
    dt=time.time()-t0
    data=open(str(outbase)+'.stdout','rb').read()
    return {'rc':r.returncode,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'wall_s':dt,
            'stdout':str(outbase)+'.stdout','stderr':str(outbase)+'.stderr'}

def parse_hcup(path):
    import re, statistics
    vals=[]
    for line in open(path,errors='ignore'):
        if 'q6_K m=8192 n=1 k=256' in line:
            m=re.search(r': (\d+) x ([0-9.]+) us',line)
            if m: vals += [float(m.group(2))]*int(m.group(1))
    if not vals: return None
    return {'count':len(vals),'median_us':statistics.median(vals),'mean_us':sum(vals)/len(vals),'min_us':min(vals),'max_us':max(vals)}

def sample_gpu(stop, out):
    vals=[]
    while not stop.is_set():
        try:
            x=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip()
            vals.append(x)
        except Exception: pass
        time.sleep(.2)
    out.extend(vals)

result={'schema':'qwen4boom.q6k-rowparallel-validation.v1','variants':{},'output_matrix':[],'perf_controls':[],'gpu_samples':{}}
for name,path in [('baseline',BASE),('rowparallel',VAR)]:
    result['variants'][name]={'library_sha256':hashlib.sha256(open(path,'rb').read()).hexdigest(),'library_bytes':path.stat().st_size}

for variant,lib in [('baseline',BASE),('rowparallel',VAR)]:
    set_lib(lib)
    for slug,prompt in PROMPTS.items():
        outbase=ROOT/f'out_{variant}_{slug}'
        r=run_completion(prompt,16,outbase,perf=False)
        r.update({'variant':variant,'case':slug,'prompt':prompt})
        result['output_matrix'].append(r)

# use the math prompt for repeated kernel-cost controls
for rep in range(3):
    for variant,lib in [('baseline',BASE),('rowparallel',VAR)]:
        set_lib(lib)
        stop=threading.Event(); samples=[]
        th=threading.Thread(target=sample_gpu,args=(stop,samples)); th.start()
        outbase=ROOT/f'perf_{variant}_r{rep}'
        r=run_completion(PROMPTS['math'],4,outbase,perf=True)
        stop.set(); th.join()
        r['hcup']=parse_hcup(r['stderr'])
        r.update({'variant':variant,'repeat':rep})
        result['perf_controls'].append(r)
        result['gpu_samples'][f'{variant}_{rep}']=samples

set_lib(VAR)
(ROOT/'validation_matrix.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
print(json.dumps({'outputs':len(result['output_matrix']),'perf':len(result['perf_controls'])},indent=2))
