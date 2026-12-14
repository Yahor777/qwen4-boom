#!/usr/bin/env python3
"""Create a diagnostic GGUF with all F32 MoE router tensors recast as bit-exact BF16."""
import argparse, importlib.util, json, mmap, os, struct, time, hashlib
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def sha256_bytes(b):return hashlib.sha256(b).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('output');ap.add_argument('--manifest',required=True);args=ap.parse_args()
 t0=time.time();ver,nt,nk,ms,me,alignment,tensors,data_start=mod.parse(args.input)
 targets={t['name']:t for t in tensors if t['name'].endswith('.ffn_gate_inp.weight') and t['type']==0}
 if len(targets)!=40:raise RuntimeError(f'expected 40 F32 router tensors, got {len(targets)}')
 if os.path.exists(args.output):raise RuntimeError('output exists')
 src_file=open(args.input,'rb');src=mmap.mmap(src_file.fileno(),0,access=mmap.ACCESS_COPY)
 replacements={};manifest={'schema':'qwen4boom.router-bf16-conversion.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'input':args.input,'output':args.output,'tensors':{}}
 for name,t in targets.items():
  raw=src[data_start+t['offset']:data_start+t['offset']+t['bytes']]
  vals=np.frombuffer(raw,dtype='<f4')
  bits=vals.view('<u4')
  low=np.count_nonzero(bits&0xffff)
  if low:raise RuntimeError(f'{name}: {low} values are not exactly BF16 representable')
  packed=np.asarray((bits>>16),dtype='<u2').tobytes()
  if len(packed)!=t['bytes']//2:raise RuntimeError(f'{name}: bad packed size')
  replacements[name]={'type':30,'payload':packed,'sha256':sha256_bytes(packed),'bytes':len(packed)}
  manifest['tensors'][name]={'old_type':'F32','new_type':'BF16','old_bytes':t['bytes'],'new_bytes':len(packed),'sha256':replacements[name]['sha256'],'bit_exactness':'all uint32 low16 bits zero; conversion is exact high-word truncation'}
 ordered=sorted(tensors,key=lambda x:x['offset']);rel=0
 for t in ordered:
  rep=replacements.get(t['name']);use=len(rep['payload']) if rep else t['bytes']
  rel=mod.align(rel,alignment);t['new_offset']=rel;t['out_bytes']=use;rel+=use
 tmp=args.output+'.tmp'
 with open(tmp,'xb') as dst:
  dst.write(b'GGUF');dst.write(struct.pack('<IQQ',ver,nt,nk));mod.copy_chunks(dst,src,me-ms,ms)
  for t in ordered:
   x=dict(t);rep=replacements.get(t['name'])
   if rep:x['type']=rep['type']
   dst.write(mod.ser_tensor_info(x))
  pad=mod.align(dst.tell(),alignment)-dst.tell()
  if pad:dst.write(b'\0'*pad)
  cur=0
  for t in ordered:
   pad=t['new_offset']-cur
   if pad:dst.write(b'\0'*pad);cur+=pad
   rep=replacements.get(t['name'])
   if rep:dst.write(rep['payload']);cur+=len(rep['payload'])
   else:mod.copy_chunks(dst,src,t['bytes'],data_start+t['offset']);cur+=t['bytes']
  final_pad=mod.align(cur,alignment)-cur
  if final_pad:dst.write(b'\0'*final_pad)
 os.replace(tmp,args.output);src.close();src_file.close()
 manifest.update({'output_size':os.path.getsize(args.output),'elapsed_seconds':time.time()-t0,'router_tensors':len(replacements),'scan_reduction_bytes_per_token':sum(t['bytes']-len(replacements[t['name']]['payload']) for t in ordered if t['name'] in replacements)})
 with open(args.manifest,'w') as f:json.dump(manifest,f,indent=2);f.write('\n')
 print(json.dumps({'output':args.output,'size':manifest['output_size'],'scan_reduction_bytes_per_token':manifest['scan_reduction_bytes_per_token'],'seconds':manifest['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
