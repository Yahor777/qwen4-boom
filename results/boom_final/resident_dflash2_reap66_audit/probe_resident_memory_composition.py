#!/usr/bin/env python3
import argparse, concurrent.futures, json, os, re, subprocess, threading, time, urllib.request
from pathlib import Path

EXACT_ENV={
 "GGML_VK_BATCH_INVARIANT_MM":"1",
 "GGML_VK_FORCE_MUL_MAT_VEC_ID":"1",
 "GGML_VK_FA_FIXED_SPLIT_K":"4",
 "GGML_VK_BATCH_INVARIANT_MM_GROUPED":"1",
}
STREAMING_ENV={
 "LLAMA_BOOM_STREAM_EXPERTS":"1",
 "LLAMA_BOOM_IO_FAIL_CLOSED":"1",
 "LLAMA_BOOM_EXPERT_STREAM_PIPELINE":"1",
 "LLAMA_SERVER_SPEC_ADAPTIVE":"0",
 "LLAMA_BOOM_SPEC_DIAG":"1",
 "LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM":"1",
 "LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ":"1",
}

def read_status(pid):
    out={}
    for line in open(f"/proc/{pid}/status"):
        parts=line.split()
        if parts and parts[0].rstrip(':') in ("VmHWM","VmRSS","RssAnon","RssFile","RssShmem","VmSwap"):
            out[parts[0].rstrip(':')]=int(parts[1])*1024
    return out

def read_rollup(pid):
    out={}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            m=re.match(r"([A-Za-z_]+):\s+(\d+) kB",line)
            if m:out[m.group(1)]=int(m.group(2))*1024
    except FileNotFoundError:pass
    return out

def read_smaps_groups(pid):
    groups={}
    header=None;vals={}
    def flush():
        nonlocal header,vals
        if header is None:return
        parts=header.split(None,5)
        name=parts[5] if len(parts)>5 else ""
        if not name:name="[anon]"
        elif name.startswith("/") and ".gguf" in name:name="[gguf-file]"
        elif "/dev/nvidia" in name:name="[nvidia]"
        elif name.startswith("["):name=name.split()[0]
        elif name.startswith("/"):name="[file-other]"
        g=groups.setdefault(name,{})
        for k,v in vals.items():g[k]=g.get(k,0)+v
        vals={}
    try:lines=open(f"/proc/{pid}/smaps",errors="replace")
    except FileNotFoundError:return {}
    with lines:
        for line in lines:
            if re.match(r"^[0-9a-f]+-[0-9a-f]+ ",line):
                flush();header=line.strip()
            else:
                m=re.match(r"(Rss|Pss|Shared_Clean|Shared_Dirty|Private_Clean|Private_Dirty|Anonymous|Swap|Locked):\s+(\d+) kB",line)
                if m:vals[m.group(1)]=int(m.group(2))*1024
    flush()
    return dict(sorted(groups.items(),key=lambda kv:kv[1].get("Rss",0),reverse=True))

def gpu_mib(pid):
    try:
        out=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
        for line in out.splitlines():
            p,m=[x.strip() for x in line.split(",")[:2]]
            if int(p)==pid:return int(m)
    except Exception:pass
    return 0

def snapshot(pid):
    return {"status":read_status(pid),"rollup":read_rollup(pid),"smaps_groups":read_smaps_groups(pid),"process_vram_mib":gpu_mib(pid)}

def post(port,prompt,n):
    body=json.dumps({"prompt":prompt,"n_predict":n,"temperature":0,"top_k":1,"seed":1000,"cache_prompt":False,"return_tokens":True}).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{port}/completion",data=body,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=180) as f:return json.load(f)

def wait_ready(proc,port,timeout=120):
    end=time.time()+timeout
    while time.time()<end:
        if proc.poll() is not None:raise RuntimeError(f"server exited {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=1);return
        except Exception:time.sleep(0.2)
    raise TimeoutError("server startup")

def run_config(args,spec,outdir):
    port=args.port+len(outdir["configs"])
    cmd=[args.server,"-m",args.model,"--host","127.0.0.1","--port",str(port),"-c",str(spec["context"]),"-b",str(args.batch),"-ub",str(args.ubatch),"-np",str(spec["parallel"]),"-ngl","all","-t",str(args.threads),"--lazy-mode","on","--load-mode","dio","--moe-cache-mib",str(args.moe_cache_mib),"--jinja","-fa","off"]
    if spec.get("draft"):
        cmd += ["-md",args.draft,"--spec-draft-ngl","all","--spec-type","draft-mtp","--spec-draft-n-max","2","--spec-draft-n-min","1","--spec-draft-p-min","0"]
    env=os.environ.copy();env.update(STREAMING_ENV);env.update(EXACT_ENV)
    log=open(Path(args.outdir)/f"{spec['name']}.server.log","w")
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
    rec={"name":spec["name"],"cmd":cmd,"env":{**STREAMING_ENV,**EXACT_ENV}}
    try:
        wait_ready(proc,port,args.startup_timeout)
        rec["after_load"]=snapshot(proc.pid)
        stop=time.time()+180;results=[];errors=[]
        def one(i):
            try:return post(port,f"Write Python code for a function that returns the nth Fibonacci number. Case {i}.",args.n_predict)
            except Exception as e:return {"error":str(e)}
        with concurrent.futures.ThreadPoolExecutor(max_workers=spec["parallel"]) as ex:
            futs=[ex.submit(one,i) for i in range(spec["parallel"])]
            time.sleep(args.active_delay)
            rec["during_requests"]=snapshot(proc.pid)
            for f in futs:results.append(f.result())
        rec["after_requests"]=snapshot(proc.pid)
        rec["errors"]=[x.get("error") for x in results if isinstance(x,dict) and x.get("error")]
        rec["completed"]=len(results)-len(rec["errors"])
    except Exception as e:
        rec["fatal_error"]=repr(e)
    finally:
        proc.terminate()
        try:proc.wait(10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()
    outdir["configs"].append(rec)
    (Path(args.outdir)/"memory_composition_probe.json").write_text(json.dumps(outdir,indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--server",required=True);ap.add_argument("--model",required=True);ap.add_argument("--draft",default="")
    ap.add_argument("--outdir",required=True);ap.add_argument("--port",type=int,default=18600)
    ap.add_argument("--batch",type=int,default=64);ap.add_argument("--ubatch",type=int,default=8)
    ap.add_argument("--threads",type=int,default=2);ap.add_argument("--moe-cache-mib",type=int,default=3328)
    ap.add_argument("--n-predict",type=int,default=32);ap.add_argument("--active-delay",type=float,default=3)
    ap.add_argument("--startup-timeout",type=float,default=120)
    args=ap.parse_args()
    Path(args.outdir).mkdir(parents=True,exist_ok=True)
    out={"schema":"qwen4boom.resident-memory-composition.v1","configs":[]}
    specs=[
      {"name":"single_ctx1024_np1_nospec","context":1024,"parallel":1},
      {"name":"concurrent_ctx2048_np10_nospec","context":2048,"parallel":10},
    ]
    if args.draft:specs.append({"name":"concurrent_ctx2048_np10_mtpw2","context":2048,"parallel":10,"draft":True})
    for spec in specs:run_config(args,spec,out)
    print(json.dumps({"status":"complete","configs":[x["name"] for x in out["configs"]]},indent=2))
if __name__=="__main__":main()
