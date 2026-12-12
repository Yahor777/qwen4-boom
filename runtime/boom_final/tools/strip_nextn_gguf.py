#!/usr/bin/env python3
"""Copy a GGUF while removing blk.40/NextN tensors, producing the no-NextN target trunk."""
import argparse,mmap,os,struct
from make_hybrid_ple_gguf import QT,align,parse,ser_tensor_info,copy_chunks

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('input'); ap.add_argument('output'); args=ap.parse_args()
 ver,nt,nk,ms,me,alignment,tensors,data_start=parse(args.input)
 ordered=sorted((t for t in tensors if not t['name'].startswith('blk.40.')),key=lambda t:t['offset'])
 removed=nt-len(ordered)
 if removed==0: raise RuntimeError('no blk.40 tensors found')
 rel=0
 for t in ordered:
  rel=align(rel,alignment); t['new_offset']=rel; rel+=t['bytes']
 src_file=open(args.input,'rb'); src=mmap.mmap(src_file.fileno(),0,access=mmap.ACCESS_COPY)
 with open(args.output+'.tmp','wb') as dst:
  dst.write(b'GGUF'); dst.write(struct.pack('<IQQ',ver,len(ordered),nk))
  copy_chunks(dst,src,me-ms,ms)
  for t in ordered: dst.write(ser_tensor_info(t))
  pad=align(dst.tell(),alignment)-dst.tell()
  if pad: dst.write(b'\0'*pad)
  cur=0
  for t in ordered:
   pad=t['new_offset']-cur
   if pad: dst.write(b'\0'*pad); cur+=pad
   copy_chunks(dst,src,t['bytes'],data_start+t['offset']); cur+=t['bytes']
 os.replace(args.output+'.tmp',args.output)
 print({'output':args.output,'size':os.path.getsize(args.output),'tensors':len(ordered),'removed_nextn_tensors':removed})
if __name__=='__main__': main()
