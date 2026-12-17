#!/usr/bin/env python3
"""Verify byte layout of a quantized fused gate/up GGUF against its unfused source."""
import argparse, importlib.util, mmap
from pathlib import Path

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('unfused'); ap.add_argument('fused'); args=ap.parse_args()
 _,un_nt,_,_,_,_,un_ts,un_ds=mod.parse(args.unfused)
 _,fu_nt,_,_,_,_,fu_ts,fu_ds=mod.parse(args.fused)
 un={t['name']:t for t in un_ts}; fu={t['name']:t for t in fu_ts}
 checked=[]; errors=[]
 with open(args.unfused,'rb') as uf0, open(args.fused,'rb') as ff0:
  um=mmap.mmap(uf0.fileno(),0,access=mmap.ACCESS_COPY); fm=mmap.mmap(ff0.fileno(),0,access=mmap.ACCESS_COPY)
  for name,t in un.items():
   if not name.endswith('.ffn_gate_exps.weight'): continue
   upname=name.replace('ffn_gate_exps.weight','ffn_up_exps.weight')
   funame=name.replace('ffn_gate_exps.weight','ffn_gate_up_exps.weight')
   if upname not in un or funame not in fu:
    errors.append((name,'missing pair')); continue
   up=un[upname]; fused=fu[funame]
   n_expert=t['dims'][2]
   per=t['bytes']//n_expert
   if fused['bytes'] != t['bytes']*2 or up['bytes'] != t['bytes']:
    errors.append((name,'byte size mismatch')); continue
   for expert in sorted({0,1,n_expert//2,n_expert-1}):
    gs=un_ds+t['offset']+expert*per; us=un_ds+up['offset']+expert*per; fs=fu_ds+fused['offset']+expert*per*2
    if um[gs:gs+per]+um[us:us+per] != fm[fs:fs+per*2]:
     errors.append((name,f'expert {expert} bytes mismatch'))
     break
   else:
    checked.append(name)
 print({'checked_layers':len(checked),'sampled_experts_per_layer':4,'tensor_counts':[un_nt,fu_nt],'errors':errors,'ok':not errors and len(checked)==40})
 raise SystemExit(0 if not errors and len(checked)==40 else 1)
if __name__=='__main__': main()
