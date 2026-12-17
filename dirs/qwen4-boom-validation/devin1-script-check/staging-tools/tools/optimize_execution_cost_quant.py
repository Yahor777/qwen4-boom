#!/usr/bin/env python3
"""Execution-cost-aware tensor-type allocation screen from llama-quant target state.

This is a fast offline surrogate, not a quality proof. It uses the activation-aware
per-tensor quantization errors measured by llama-quant and explicitly prices routed
expert bytes at expert_used_count/expert_count for execution traffic while charging
all bytes against the package-size constraint.
"""
import argparse,json,re,sys
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
import gguf
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from parse_bpw_state import load

def typenames(t):return str(t.tensor_type).split('.')[-1].lower()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('state')
 ap.add_argument('reference_gguf')
 ap.add_argument('--target-size',type=int,default=18795708096)
 ap.add_argument('--expert-used',type=int,default=8)
 ap.add_argument('--expert-count',type=int,default=256)
 ap.add_argument('--out-prefix',required=True)
 args=ap.parse_args()
 st=load(args.state)
 r=gguf.GGUFReader(args.reference_gguf)
 actual={t.name:(typenames(t),int(t.n_bytes)) for t in r.tensors}
 file_size=Path(args.reference_gguf).stat().st_size
 data_size=sum(x[1] for x in actual.values())
 overhead=file_size-data_size
 # Preserve the release-critical sparse/resident tensors and the small sensitive projections exactly
 # as in the denseq4 recipe. Everything else present in the target state is variable.
 pin_exact={
  'output.weight':'q5_K',
  'token_embd.weight':'iq4_nl',
  'per_layer_token_embd.weight':'q1_0',
 }
 pin_regex=[
  (re.compile(r'(^|\.)ple_(key|value)\.weight$'),'bf16'),
  (re.compile(r'(^|\.)ple_conv1d\.weight$'),'bf16'),
  (re.compile(r'(^|\.)indexer\.(k|q)_proj\.weight$'),'bf16'),
 ]
 def pinned_type(name):
  if name in pin_exact:return pin_exact[name]
  for rx,t in pin_regex:
   if rx.search(name):return t
  return None
 fixed_data=overhead
 fixed_active=0.0
 fixed_detail=[]
 missing=[]
 variable={}
 for name,x in st.items():
  pt=pinned_type(name)
  if pt:
   if name not in actual:missing.append(('pin-missing-ref',name,pt));continue
   at,ab=actual[name]
   if at.lower()!=pt.lower():missing.append(('pin-type-mismatch',name,pt,at))
   fixed_data+=ab;fixed_detail.append((name,pt,ab))
   if name=='output.weight':fixed_active+=ab
  else:variable[name]=x
 for name,(typ,byt) in actual.items():
  if name not in st:
   fixed_data+=byt;fixed_detail.append((name,typ,byt))
   # fixed router/norm/small dense projections are read every token; sparse PLE and embeddings are not
   if name.startswith('blk.') and 'ple_' not in name:
    fixed_active+=byt
   elif not name.startswith(('token_embd','per_layer_token_embd')) and 'ple_' not in name and name!='output.weight':
    fixed_active+=byt
 factor=args.expert_used/args.expert_count
 def is_routed(n):return any(z in n for z in ('ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight'))
 def metrics(sel):
  disk=fixed_data+sum(c['bytes'] for c in sel.values())
  active=fixed_active+sum(c['bytes']*(factor if is_routed(n) else 1.0) for n,c in sel.items())
  err=sum(c['error'] for c in sel.values())
  return disk,active,err
 def choose(mu,ratio):
  sel={}
  for n,x in variable.items():
   af=factor if is_routed(n) else 1.0
   sel[n]=min(x['candidates'],key=lambda c:c['error']+mu*(c['bytes']+ratio*af*c['bytes']))
  return sel
 def alloc_for_ratio(ratio):
  lo,hi=1e-12,1e-3
  # high multiplier must reach the minimum-byte selection
  for _ in range(80):
   mid=(lo*hi)**0.5
   sel=choose(mid,ratio);disk,_,_=metrics(sel)
   if disk>args.target_size:lo=mid
   else:hi=mid
  # hi is feasible. Keep the feasible endpoint, then scan nearby multipliers for closer feasible discrete points.
  best=None
  for mul in [hi*(0.90**i) for i in range(0,80)]:
   sel=choose(mul,ratio);disk,active,err=metrics(sel)
   if disk<=args.target_size:
    row={'ratio':ratio,'mu':mul,'selection':sel,'disk_bytes':disk,'active_bytes_per_token':active,'proxy_error':err}
    if best is None or (err,-disk)<(best['proxy_error'],-best['disk_bytes']):best=row
    if disk>=args.target_size*0.999:break
  return best
 # reference allocations for comparison: exact actual autoexperts artifact and denseq4/uniform-q3 conceptual baseline
 def actual_selection():
  sel={};bad=[]
  for n,x in variable.items():
   typ=actual[n][0]
   cs={c['type'].lower():c for c in x['candidates']}
   if typ not in cs:bad.append((n,typ));continue
   sel[n]=cs[typ]
  return sel,bad
 actual_sel,bad=actual_selection()
 def conceptual_denseq4_q3():
  sel={};bad=[]
  for n,x in variable.items():
   if is_routed(n):want='q3_k'
   elif re.search(r'ssm_beta_alpha\.weight$|hc_(attn|ffn)_down_inject\.weight$|output_hc_(down|up)\.weight$',n):want='q6_k'
   else:want='q4_k'
   cs={c['type'].lower():c for c in x['candidates']}
   if want not in cs:bad.append((n,want));continue
   sel[n]=cs[want]
  return sel,bad
 uniform_sel,ubad=conceptual_denseq4_q3()
 rows=[]
 for sel,label,missingx in [(actual_sel,'autoexperts_actual',bad),(uniform_sel,'denseq4_uniform_q3_experts',ubad)]:
  disk,active,err=metrics(sel)
  rows.append({'label':label,'disk_bytes':disk,'disk_mib':disk/1048576,'active_bytes_per_token':active,'active_mib_per_token':active/1048576,'proxy_error':err,'missing':missingx[:20],'missing_count':len(missingx)})
 allout=[]
 for ratio in [0,1,3,10,31,100,300]:
  z=alloc_for_ratio(ratio)
  if z:
   disk,active,err=z['disk_bytes'],z['active_bytes_per_token'],z['proxy_error']
   rows.append({'label':'execution_cost_ratio_'+str(ratio),'ratio':ratio,'mu':z['mu'],'disk_bytes':disk,'disk_mib':disk/1048576,'active_bytes_per_token':active,'active_mib_per_token':active/1048576,'proxy_error':err})
   types={n:c['type'] for n,c in z['selection'].items()}
   allout.append((ratio,z,types))
 summary={'schema':'qwen4boom.execution-cost-quant-screen.v1','target_size':args.target_size,'reference_gguf':args.reference_gguf,'fixed_bytes_including_metadata':fixed_data,'fixed_active_bytes_per_token':fixed_active,'fixed_detail_count':len(fixed_detail),'rows':rows,'notes':['proxy_error is the additive activation-aware tensor error recorded by llama-quant; it is not a downstream quality guarantee','routed expert execution bytes use linear topk scaling only','pinned tensors preserve output/token/per-layer-token embeddings/PLE/indexer types from the reference recipe']}
 Path(args.out_prefix+'.json').write_text(json.dumps(summary,indent=2)+'\n')
 for ratio,z,types in allout:
  with open(f'{args.out_prefix}_r{ratio}.pins','w') as f:
   f.write('# execution-cost-aware allocation; generated offline from bpwstate\n')
   # fixed pins, exact names are safer than regexes for generated reproducibility
   for n,t,b in sorted(fixed_detail):
    if n in st:f.write(f'{n}={t}\n')
   for n,t in sorted(types.items()):f.write(f'{n}={t}\n')
 print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
