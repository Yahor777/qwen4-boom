#!/usr/bin/env python3
"""Run controlled llama-cli generation-speed probes and write JSONL."""
import argparse,json,re,subprocess,time
from pathlib import Path

PAT=re.compile(r'\[\s*Prompt:\s*([0-9.]+) t/s \| Generation:\s*([0-9.]+) t/s\s*\]')

def run_one(llama,model,threads,ctx,n_tokens,repeat,extra):
    cmd=[llama,'-m',model,'-ngl','0','-t',str(threads),'-c',str(ctx),'-st','--simple-io','--reasoning','off','-p','What is 17 multiplied by 23? Answer with only the number.','-n',str(n_tokens),'--temp','0']+extra
    t0=time.time()
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
    wall=time.time()-t0
    txt=p.stdout+p.stderr
    m=PAT.search(txt)
    return {
      'repeat':repeat,'returncode':p.returncode,'wall_seconds':round(wall,3),
      'prompt_tps':float(m.group(1)) if m else None,
      'generation_tps':float(m.group(2)) if m else None,
      'correct_391':'391' in p.stdout,
      'command':cmd,
      'stdout_tail':p.stdout[-500:],'stderr_tail':p.stderr[-500:],
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--llama',required=True)
    ap.add_argument('--model',action='append',required=True)
    ap.add_argument('--label',action='append',required=True)
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--ctx',type=int,default=1024)
    ap.add_argument('--n-tokens',type=int,default=32)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--extra-arg',action='append',default=[])
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    if len(args.model)!=len(args.label): raise SystemExit('model/label count mismatch')
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
      for label,model in zip(args.label,args.model):
        for rep in range(args.repeats):
          row=run_one(args.llama,model,args.threads,args.ctx,args.n_tokens,rep,args.extra_arg)
          row.update({'label':label,'model':model,'threads':args.threads,'ctx':args.ctx,'n_tokens':args.n_tokens})
          f.write(json.dumps(row)+'\n'); f.flush()
          print(label,rep,row['generation_tps'],row['correct_391'])
if __name__=='__main__': main()
