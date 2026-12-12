#!/usr/bin/env python3
"""Quantize the BF16 per_layer_token_embd tensor of a local GGUF to exact ggml Q2_0 blocks."""
import argparse, importlib.util, json, mmap, os, time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('input'); ap.add_argument('output'); ap.add_argument('--chunk-blocks',type=int,default=262144)
 args=ap.parse_args(); t0=time.time()
 _,_,_,_,_,_,ts,ds=mod.parse(args.input)
 matches=[t for t in ts if t['name']=='per_layer_token_embd.weight']
 if len(matches)!=1: raise RuntimeError('expected exactly one per_layer_token_embd.weight')
 t=matches[0]
 if t['type']!=30: raise RuntimeError(f'expected BF16 type 30, got {t["type"]}')
 ne=1
 for d in t['dims']: ne*=d
 if ne%64: raise RuntimeError('element count is not divisible by Q2_0 block size 64')
 nblocks=ne//64; out_size=nblocks*18
 if os.path.exists(args.output): raise RuntimeError('output exists')
 tmp=args.output+'.tmp'
 done=0
 if os.path.exists(tmp):
  have=os.path.getsize(tmp)
  if have%18: raise RuntimeError(f'partial output size {have} is not block aligned')
  done=have//18
  if done>nblocks: raise RuntimeError('partial output is larger than expected')
 mode='r+b' if done else 'xb'
 with open(args.input,'rb') as f0, open(tmp,mode) as out:
  if done: out.seek(done*18)
  src=mmap.mmap(f0.fileno(),0,access=mmap.ACCESS_COPY)
  base=ds+t['offset']
  while done<nblocks:
    nb=min(args.chunk_blocks,nblocks-done); nelem=nb*64
    byte_off=base+done*64*2
    raw=np.frombuffer(src,dtype='<u2',count=nelem,offset=byte_off)
    bits=raw.astype(np.uint32)<<16
    x=bits.view(np.float32).reshape(nb,64)
    d=np.abs(x).max(axis=1)
    inv=np.divide(1.0,d,out=np.zeros_like(d),where=d>0)
    scaled=x*inv[:,None]
    q=np.sign(scaled)*np.floor(np.abs(scaled)+0.5)+1.0
    q=np.clip(q,0,3).astype(np.uint8).reshape(nb,16,4)
    packed=(q[:,:,0] | (q[:,:,1]<<2) | (q[:,:,2]<<4) | (q[:,:,3]<<6)).astype(np.uint8)
    scales=np.float16(d).view(np.uint16).astype('<u2',copy=False).view(np.uint8).reshape(nb,2)
    buf=np.empty((nb,18),dtype=np.uint8); buf[:,0:2]=scales; buf[:,2:]=packed
    out.write(buf.tobytes()); done+=nb
    if done%(args.chunk_blocks*16)==0 or done==nblocks: print(json.dumps({'blocks':done,'of':nblocks,'seconds':time.time()-t0}),flush=True)
 os.replace(args.output+'.tmp',args.output)
 actual=os.path.getsize(args.output)
 if actual!=out_size: raise RuntimeError(f'output size {actual} != expected {out_size}')
 print(json.dumps({'output':args.output,'size':actual,'blocks':nblocks,'seconds':time.time()-t0},indent=2))
if __name__=='__main__': main()
