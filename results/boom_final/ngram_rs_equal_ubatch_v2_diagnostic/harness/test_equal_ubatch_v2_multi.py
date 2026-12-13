exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
import concurrent.futures,time
from pathlib import Path

def run_multi(name,spec_args,extra_env,port,ub,bmult,n=24):
 cmd=[EXE,'-m',MODEL,'-c','512','-b',str(bmult*ub),'-ub',str(ub),'-ngl','all','-t','4','--host','127.0.0.1','--port',str(port),'--parallel','2','--cont-batching','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','--reasoning','off','--ctx-checkpoints','0','-v']+spec_args
 env=os.environ.copy();env.update(BASE_ENV);env.update(extra_env)
 logp=Path(f'/tmp/{name}.server.log');f=open(logp,'wb');p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 out={'name':name,'server_cmd':cmd,'env_extra':extra_env,'port':port,'ubatch':ub,'parallel':2,'batch':bmult*ub}
 try:
  out['startup_seconds']=wait(port,p)
  comp(port,'Warmup. Answer briefly.',4)
  prompt=('1 2 3 4 '*6).strip()
  t0=time.perf_counter()
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
   futs=[ex.submit(comp,port,prompt,n) for _ in range(2)]
   rows=[fu.result() for fu in futs]
  group_wall=time.perf_counter()-t0
  for i,r in enumerate(rows):r['prompt_name']=f'digits_slot{i}';r['repeat']=0
  out['rows']=rows;out['group_wall_seconds']=group_wall
 finally:
  if p.poll() is None:
   p.terminate()
   try:p.wait(7)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  f.close()
 txt=logp.read_text(errors='replace');out['log_analysis']=log_analysis(txt)
 Path(f'/tmp/{name}.json').write_text(json.dumps(out,indent=2)+'\n')
 print(name,json.dumps(out['log_analysis']),flush=True)
 for r in rows:print(name,r['prompt_name'],r['wall_seconds'],r['tokens_sha256'],r['timings'],flush=True)

base=['--spec-type','ngram-map-k','--spec-ngram-map-k-size-n','2','--spec-ngram-map-k-size-m','1','--spec-synth-rates','0']
run_multi('equb2_multi_ckpt_b8',base,{'LLAMA_BOOM_SPEC_NGRAM_RS':'0'},9984,2,4)
run_multi('equb2_multi_rs_equal_b8',base,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1','LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH':'1','LLAMA_BATCH_DEBUG':'1'},9985,2,4)
