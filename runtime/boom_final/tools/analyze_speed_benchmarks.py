#!/usr/bin/env python3
"""Summarize one or more server_speed_benchmark JSON files, including per-task statistics and output equality."""
import argparse,json,statistics
from pathlib import Path

def mean(xs): return sum(xs)/len(xs) if xs else None

def summarize(path):
 d=json.load(open(path))
 rows=[]
 for m in d['measurements']:
  rows.append(m)
 out={'file':str(path),'status':d['status'],'summary':d['summary'],'tasks':{},'content_sha256':{}}
 for task in sorted({m['task'] for m in rows}):
  xs=[m for m in rows if m['task']==task]
  out['tasks'][task]={
   'decode_after_ttft_tps_mean':mean([m['accepted_output_tokens_per_second_after_ttft'] for m in xs if m.get('accepted_output_tokens_per_second_after_ttft')]),
   'server_predicted_tps_mean':mean([m.get('server_timings',{}).get('predicted_per_second') for m in xs if m.get('server_timings',{}).get('predicted_per_second')]),
   'ttft_seconds_mean':mean([m['ttft_seconds'] for m in xs if m.get('ttft_seconds')]),
   'read_bytes_mean':mean([m['process_read_bytes_delta'] for m in xs]),
   'completion_tokens':sorted({m['completion_tokens'] for m in xs}),
   'content_sha256':sorted({m['content_sha256'] for m in xs}),
  }
  out['content_sha256'][task]=sorted({m['content_sha256'] for m in xs})
 dn=sum(m.get('server_timings',{}).get('draft_n',0) for m in rows)
 da=sum(m.get('server_timings',{}).get('draft_n_accepted',0) for m in rows)
 out['draft_tokens_total']=dn
 out['draft_accepted_total']=da
 out['draft_acceptance_rate']=da/dn if dn else None
 return out

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('files',nargs='+'); ap.add_argument('--output')
 a=ap.parse_args()
 res=[summarize(Path(f)) for f in a.files]
 cmp={}
 if len(res)>=2:
  base=res[0]
  for other in res[1:]:
   key=other['file']
   cmp[key]={}
   for task,shas in base['content_sha256'].items():
    os=other['content_sha256'].get(task,[])
    cmp[key][task]={'base_unique_outputs':len(shas),'other_unique_outputs':len(os),'exact_sha_overlap':sorted(set(shas)&set(os)),'exact_same_single_output':len(shas)==1 and shas==os}
 out={'schema':'qwen4boom.speed-benchmark-analysis.v1','benchmarks':res,'content_comparison_vs_first':cmp}
 txt=json.dumps(out,indent=2)+'\n'
 if a.output: Path(a.output).write_text(txt)
 print(txt)
if __name__=='__main__': main()
