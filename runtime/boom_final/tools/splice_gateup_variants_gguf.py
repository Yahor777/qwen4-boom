#!/usr/bin/env python3
"""Splice selected fused gate/up expert layers from a higher-bit donor GGUF into a base GGUF."""
import argparse, importlib.util, mmap, os, struct, time
from pathlib import Path

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('donor'); ap.add_argument('output'); ap.add_argument('--high-layers',required=True,help='comma list or ranges, example 24-39')
 args=ap.parse_args()
 layers=set()
 for part in args.high_layers.split(','):
  if '-' in part:
   a,b=part.split('-',1); layers.update(range(int(a),int(b)+1))
  elif part.strip(): layers.add(int(part))
 if not layers: raise SystemExit('empty layer selection')
 t0=time.time()
 ver,nt,nk,ms,me,alignment,base_ts,bds=mod.parse(args.base)
 _,dnt,_,_,_,_,don_ts,dds=mod.parse(args.donor)
 if dnt!=nt: raise RuntimeError(f'tensor count mismatch base={nt} donor={dnt}')
 don={t['name']:t for t in don_ts}
 out_ts=[]; nrepl=0
 for t in sorted(base_ts,key=lambda x:x['offset']):
  use=t; donor=False
  if t['name'].endswith('.ffn_gate_up_exps.weight'):
   try: layer=int(t['name'].split('.')[1])
   except Exception: layer=-1
   if layer in layers:
    if t['name'] not in don: raise RuntimeError('missing donor tensor '+t['name'])
    cand=don[t['name']]
    if cand['dims']!=t['dims']: raise RuntimeError(f'dims mismatch {t["name"]}: {t["dims"]} vs {cand["dims"]}')
    use=cand; donor=True; nrepl+=1
  out_ts.append(dict(use,kind='donor' if donor else 'base',base=t,donor_tensor=use))
 if nrepl!=len(layers): raise RuntimeError(f'replaced {nrepl}, expected {len(layers)}')
 rel=0
 for t in out_ts:
  rel=mod.align(rel,alignment); t['new_offset']=rel; rel+=t['bytes']
 with open(args.base,'rb') as bf0, open(args.donor,'rb') as df0:
  bm=mmap.mmap(bf0.fileno(),0,access=mmap.ACCESS_COPY); dm=mmap.mmap(df0.fileno(),0,access=mmap.ACCESS_COPY)
  tmp=args.output+'.tmp'
  with open(tmp,'xb') as dst:
   dst.write(b'GGUF'); dst.write(struct.pack('<IQQ',ver,nt,nk)); mod.copy_chunks(dst,bm,me-ms,ms)
   for t in out_ts: dst.write(mod.ser_tensor_info(t))
   pad=mod.align(dst.tell(),alignment)-dst.tell()
   if pad: dst.write(b'\0'*pad)
   cur=0
   for t in out_ts:
    pad=t['new_offset']-cur
    if pad: dst.write(b'\0'*pad); cur+=pad
    if t['kind']=='donor': mod.copy_chunks(dst,dm,t['bytes'],dds+t['donor_tensor']['offset'])
    else: mod.copy_chunks(dst,bm,t['bytes'],bds+t['base']['offset'])
    cur+=t['bytes']
   final_pad=mod.align(cur,alignment)-cur
   if final_pad: dst.write(b'\0'*final_pad)
  os.replace(tmp,args.output)
 print({'output':args.output,'size':os.path.getsize(args.output),'layers_from_donor':sorted(layers),'seconds':time.time()-t0})
if __name__=='__main__': main()
