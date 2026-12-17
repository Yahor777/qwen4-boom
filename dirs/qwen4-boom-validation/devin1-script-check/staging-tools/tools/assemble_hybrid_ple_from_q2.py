#!/usr/bin/env python3
"""Assemble a QPLEH01 hybrid PLE blob from an existing q1 GGUF tensor, a full optimized Q2 row blob, and selected row ids."""
import argparse,mmap,os,struct,sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).parent))
from make_hybrid_ple_gguf import parse

def align(x,a=32): return (x+a-1)//a*a
def put32(buf,off,v): struct.pack_into('<I',buf,off,v)
def put64(buf,off,v): struct.pack_into('<Q',buf,off,v)

def read_freq(path):
 out=[]
 with open(path,'rb') as f:
  if f.read(4)!=b'PLFQ': raise ValueError('bad PLFQ magic')
  while 1:
   b=f.read(8)
   if not b: break
   if len(b)!=8: raise ValueError('truncated PLFQ')
   row,count=struct.unpack('<II',b)
   out.append((row,count))
 return out

def copy_chunks(dst,src,n,pos,chunk=64*1024*1024):
 done=0
 while done<n:
  z=min(chunk,n-done)
  dst.write(src[pos+done:pos+done+z]); done+=z

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('q1_gguf'); ap.add_argument('full_q2_blob'); ap.add_argument('freq_plfq'); ap.add_argument('output'); ap.add_argument('--min-count',type=int,default=1)
 args=ap.parse_args()
 ver,nt,nk,ms,me,alignment,tensors,data_start=parse(args.q1_gguf)
 ple=next(t for t in tensors if t['name']=='per_layer_token_embd.weight')
 if ple['type']!=41: raise ValueError(f"expected q1_0 PLE type 41, got {ple['type']}")
 rows=ple['bytes']//18
 if rows*18!=ple['bytes']: raise ValueError('q1 PLE byte size is not row aligned')
 if os.path.getsize(args.full_q2_blob)!=rows*36: raise ValueError('full q2 blob size mismatch')
 ids=sorted({r for r,c in read_freq(args.freq_plfq) if r<rows and c>=args.min_count})
 nq2=len(ids); nq1=rows-nq2
 ids_off=128; q1_off=align(ids_off+nq2*4); q2_off=align(q1_off+nq1*18); total=q2_off+nq2*36
 qf=open(args.q1_gguf,'rb'); q1src=mmap.mmap(qf.fileno(),0,access=mmap.ACCESS_COPY)
 bf=open(args.full_q2_blob,'rb'); q2src=mmap.mmap(bf.fileno(),0,access=mmap.ACCESS_COPY)
 q1base=data_start+ple['offset']
 with open(args.output+'.tmp','wb') as dst:
  hdr=bytearray(128); hdr[:8]=b'QPLEH01\0'; put32(hdr,8,1); put32(hdr,12,128); put64(hdr,16,rows); put64(hdr,24,nq2); put64(hdr,32,ids_off); put64(hdr,40,q1_off); put64(hdr,48,q2_off); put64(hdr,56,total)
  dst.write(hdr)
  for r in ids: dst.write(struct.pack('<I',r))
  dst.write(b'\0'*(q1_off-dst.tell()))
  prev=0
  for r in ids:
   if r>prev: copy_chunks(dst,q1src,(r-prev)*18,q1base+prev*18)
   prev=r+1
  if rows>prev: copy_chunks(dst,q1src,(rows-prev)*18,q1base+prev*18)
  dst.write(b'\0'*(q2_off-dst.tell()))
  for r in ids: copy_chunks(dst,q2src,36,r*36)
  if dst.tell()!=total: raise RuntimeError((dst.tell(),total))
 os.replace(args.output+'.tmp',args.output)
 print({'output':args.output,'rows':rows,'nq2':nq2,'size':total,'min_count':args.min_count})
if __name__=='__main__': main()
