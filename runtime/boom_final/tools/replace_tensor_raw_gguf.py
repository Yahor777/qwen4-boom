#!/usr/bin/env python3
"""Replace one GGUF tensor payload/type with an external raw quantized blob."""
import argparse, importlib.util, json, mmap, os, struct, time
from pathlib import Path

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('input'); ap.add_argument('tensor'); ap.add_argument('raw'); ap.add_argument('type',type=int); ap.add_argument('output'); args=ap.parse_args()
 t0=time.time(); ver,nt,nk,ms,me,alignment,ts,bds=mod.parse(args.input)
 matches=[t for t in ts if t['name']==args.tensor]
 if len(matches)!=1: raise RuntimeError('expected exactly one target tensor')
 target=matches[0]; raw_size=os.path.getsize(args.raw)
 if raw_size<=0: raise RuntimeError('empty raw input')
 ordered=sorted(ts,key=lambda x:x['offset']); rel=0
 for t in ordered:
  use_bytes=raw_size if t['name']==args.tensor else t['bytes']
  rel=mod.align(rel,alignment); t['new_offset']=rel; t['out_bytes']=use_bytes; rel+=use_bytes
 if os.path.exists(args.output): raise RuntimeError('output exists')
 with open(args.input,'rb') as f0, open(args.raw,'rb') as rf0:
  src=mmap.mmap(f0.fileno(),0,access=mmap.ACCESS_COPY); raw=mmap.mmap(rf0.fileno(),0,access=mmap.ACCESS_COPY)
  tmp=args.output+'.tmp'
  with open(tmp,'xb') as dst:
   dst.write(b'GGUF'); dst.write(struct.pack('<IQQ',ver,nt,nk)); mod.copy_chunks(dst,src,me-ms,ms)
   for t in ordered:
    x=dict(t)
    if t['name']==args.tensor: x['type']=args.type; x['bytes']=raw_size
    else: x['bytes']=t['bytes']
    x['new_offset']=t['new_offset']
    dst.write(mod.ser_tensor_info(x))
   pad=mod.align(dst.tell(),alignment)-dst.tell()
   if pad: dst.write(b'\0'*pad)
   cur=0
   for t in ordered:
    pad=t['new_offset']-cur
    if pad: dst.write(b'\0'*pad); cur+=pad
    if t['name']==args.tensor: mod.copy_chunks(dst,raw,raw_size,0); cur+=raw_size
    else: mod.copy_chunks(dst,src,t['bytes'],bds+t['offset']); cur+=t['bytes']
   final_pad=mod.align(cur,alignment)-cur
   if final_pad: dst.write(b'\0'*final_pad)
  src.close(); raw.close()
 os.replace(tmp,args.output)
 print(json.dumps({'output':args.output,'size':os.path.getsize(args.output),'tensor':args.tensor,'old_type':target['type'],'new_type':args.type,'raw_size':raw_size,'seconds':time.time()-t0},indent=2))
if __name__=='__main__': main()
