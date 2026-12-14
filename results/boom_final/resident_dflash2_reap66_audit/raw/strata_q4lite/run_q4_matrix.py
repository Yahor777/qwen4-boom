#!/usr/bin/env python3
import subprocess, os, re, json, time, pathlib, sys
ROOT=pathlib.Path('/home/ubuntu/sprint-speed-audit/strata-run')
ENG=ROOT/'engine/x/strata-q4-lite'
BASE=[
 str(ENG),'--model',str(ROOT/'models/Qwen4-35B-A3B-Compact.strata'),'--ple-gguf',str(ROOT/'models/Qwen4-35B-A3B-PLE-Q4.gguf'),
 '--vram-cap-mib','6144','--ple-io','direct','--kv','int8','--max-ctx','8192','--usage-profile','off'
]

def run(name, extra, gen=64, timeout=600, spenv=None):
    spenv=spenv or {}
    log=ROOT/'logs'/f'{name}.log'
    envargs=['LD_LIBRARY_PATH='+str(ROOT/'engine/x')]+[str(k)+'='+str(v) for k,v in spenv.items()]
    cmd=['/usr/bin/time','-v','env']+envargs+BASE+extra+['--prompts',str(ROOT/'prompts.txt'),'--gen',str(gen)]
    t=time.time()
    with open(log,'w') as f:
        p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    s=log.read_text(errors='replace')
    def rg(pat,cast=float,default=None):
        m=re.search(pat,s)
        return cast(m.group(1)) if m else default
    out={'name':name,'exit':p.returncode,'wall':time.time()-t,'log':str(log)}
    out.update({
      'plain_tps':rg(r'plain ([0-9.]+) tok/s'),
      'spec_tps':rg(r'spec K=\d+ ([0-9.]+) tok/s'),
      'df2_tps':rg(r'dflash2 N=\d+ ([0-9.]+) tok/s'),
      'spec_ratio':rg(r'spec K=\d+ [0-9.]+ tok/s \(x([0-9.]+)\)'),
      'df2_ratio':rg(r'dflash2 N=\d+ [0-9.]+ tok/s \(x([0-9.]+)\)'),
      'tok_round':rg(r'([0-9.]+) tokens/round'),
      'identical':rg(r'SUMMARY: (\d+ / \d+ prompts identical)',str),
      'ssd_gib':rg(r'SSD tier: \d+ layer calls, \d+ ring hits, \d+ reads \(([0-9.]+) GiB\)'),
      'ssd_wait_s':rg(r'SSD tier: \d+ layer calls, \d+ ring hits, \d+ reads \([0-9.]+ GiB\), ([0-9.]+) s waiting'),
      'ring_hits':rg(r'SSD tier: \d+ layer calls, (\d+) ring hits',int),
      'ssd_reads':rg(r'SSD tier: \d+ layer calls, \d+ ring hits, (\d+) reads',int),
      'layer_calls':rg(r'SSD tier: (\d+) layer calls',int),
      'experts_card_pct':rg(r'(\d+(?:\.\d+)?) % of the experts\), the rest in pinned RAM'),
      'experts_ssd_pct':rg(r'(\d+(?:\.\d+)?) %\)\ stay in the model file'),
      'maxrss_kb':rg(r'Maximum resident set size \(kbytes\): (\d+)',int),
      'fs_inputs':rg(r'File system inputs: (\d+)',int),
      'user_s':rg(r'User time \(seconds\): ([0-9.]+)'),
      'sys_s':rg(r'System time \(seconds\): ([0-9.]+)'),
      'elapsed_s':rg(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):(\d+)',lambda x:x),
    })
    # parse elapsed manually
    m=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)',s)
    if m:
      parts=[float(x) for x in m.group(1).split(':')]
      out['elapsed_s']=parts[-1]+60*(parts[-2] if len(parts)>1 else 0)+3600*(parts[-3] if len(parts)>2 else 0)
    out['total_cpu_s']=(out.get('user_s') or 0)+(out.get('sys_s') or 0)
    # outputs: both plain and spec in prompts mode when a drafter is used; caller supplies mode token count
    return out

if __name__=='__main__':
  specs=json.load(open(sys.argv[1])) if len(sys.argv)>1 else []
  rows=[]
  for sp in specs:
    rows.append(run(sp['name'],sp.get('extra',[]),sp.get('gen',64),sp.get('timeout',900),sp.get('env',{})))
    print(json.dumps(rows[-1]),flush=True)
  out=ROOT/'matrix_results.json'
  out.write_text(json.dumps(rows,indent=2))
  print('WROTE',out)
