#!/usr/bin/env python3
"""Build/run the optimized MSE Q2_0 quantizer for the BF16 PLE tensor in a GGUF."""
import argparse, importlib.util, os, subprocess
from pathlib import Path

spec=importlib.util.spec_from_file_location('fuse',Path(__file__).with_name('fuse_quantized_gate_up_gguf.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('input'); ap.add_argument('output'); ap.add_argument('--binary',default='/home/ubuntu/models/quantize_ple_q2_0_opt')
 args=ap.parse_args()
 _,_,_,_,_,_,ts,ds=mod.parse(args.input)
 matches=[t for t in ts if t['name']=='per_layer_token_embd.weight']
 if len(matches)!=1: raise RuntimeError('expected exactly one per_layer_token_embd.weight')
 t=matches[0]
 if t['type']!=30: raise RuntimeError(f'expected BF16 type 30, got {t["type"]}')
 ne=1
 for dim in t['dims']: ne*=dim
 if ne%64: raise RuntimeError('element count is not divisible by Q2_0 block size 64')
 src=Path(__file__).with_name('quantize_ple_q2_0_opt.cpp')
 if not os.path.exists(args.binary) or os.path.getmtime(args.binary)<os.path.getmtime(src):
  subprocess.run(['g++','-O3','-march=native','-ffast-math','-fopenmp',str(src),'-o',args.binary],check=True)
 print({'tensor_offset':ds+t['offset'],'elements':ne,'blocks':ne//64},flush=True)
 subprocess.run([args.binary,args.input,str(ds+t['offset']),str(ne//64),args.output],check=True)
if __name__=='__main__': main()
