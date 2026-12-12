#!/usr/bin/env python3
"""Rewrite qwen4exp.expert_used_count as a per-layer uint32 array in a GGUF copy."""
import argparse, json, os, struct, time
from pathlib import Path

SCALAR_SIZES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def align(x,a): return (x+a-1)//a*a

def scan_value(f,t):
    if t in SCALAR_SIZES: return f.read(SCALAR_SIZES[t])
    if t==8:
        n=struct.unpack('<Q',f.read(8))[0]; return struct.pack('<Q',n)+f.read(n)
    if t==9:
        head=f.read(12); et,n=struct.unpack('<IQ',head)
        out=bytearray(head)
        if et==8:
            for _ in range(n):
                sl=f.read(8); ln=struct.unpack('<Q',sl)[0]; out+=sl; out+=f.read(ln)
        elif et in SCALAR_SIZES: out+=f.read(SCALAR_SIZES[et]*n)
        else: raise RuntimeError(f'unsupported array element type {et}')
        return bytes(out)
    raise RuntimeError(f'unsupported metadata type {t}')

def tensor_info_size(f):
    start=f.tell(); nlen=struct.unpack('<Q',f.read(8))[0]; f.seek(nlen,1)
    nd=struct.unpack('<I',f.read(4))[0]; f.seek(8*nd+4+8,1)
    return f.tell()-start

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--arch',default='qwen4exp'); ap.add_argument('--values',required=True,help='40 comma-separated per-layer top-k values')
    args=ap.parse_args()
    vals=[int(x) for x in args.values.split(',') if x.strip()]
    if not vals or len(vals)>512 or any(x<1 or x>256 for x in vals): raise RuntimeError('need 1..512 comma values in [1,256]')
    key_name=f'{args.arch}.expert_used_count'; t0=time.time()
    src=Path(args.input); dst=Path(args.output)
    if dst.exists(): raise RuntimeError(f'output exists: {dst}')
    with open(src,'rb') as f:
        head=f.read(24); magic,ver,nt,nkv=struct.unpack('<4sIQQ',head)
        if magic!=b'GGUF': raise RuntimeError('not GGUF')
        kvs=[]; found=False; old_desc=None
        for _ in range(nkv):
            klen=struct.unpack('<Q',f.read(8))[0]; key=f.read(klen).decode()
            vt=struct.unpack('<I',f.read(4))[0]; raw=scan_value(f,vt)
            if key==key_name:
                found=True
                if vt==9:
                    et,n=struct.unpack('<IQ',raw[:12]); old_desc=f'array type {et} len {n}'
                else:
                    old_desc=f'scalar type {vt} value {struct.unpack("<I",raw[:4])[0] if vt==4 else "?"}'
            kvs.append((key,vt,raw))
        if not found: raise RuntimeError(key_name+' not found')
        ti_start=f.tell()
        ti_len=sum(tensor_info_size(f) for _ in range(nt))
        header_end=f.tell()
        f.seek(ti_start)
        tensor_infos=f.read(ti_len)
        alignment=32
        for k,vt,raw in kvs:
            if k=='general.alignment' and vt==4: alignment=struct.unpack('<I',raw)[0]
        data_start=align(header_end,alignment)
        f.seek(data_start)
        tmp=str(dst)+'.tmp'
        with open(tmp,'xb') as out:
            out.write(head)
            arr=struct.pack('<IQ',4,len(vals))+b''.join(struct.pack('<I',x) for x in vals)
            for key,vt,raw in kvs:
                kb=key.encode(); out.write(struct.pack('<Q',len(kb))+kb)
                if key==key_name:
                    out.write(struct.pack('<I',9)+arr)
                else:
                    out.write(struct.pack('<I',vt)+raw)
            out.write(tensor_infos)
            pos=out.tell(); pad=align(pos,alignment)-pos
            if pad: out.write(b'\0'*pad)
            while True:
                chunk=f.read(64*1024*1024)
                if not chunk: break
                out.write(chunk)
    os.replace(tmp,args.output)
    print(json.dumps({'output':args.output,'size':os.path.getsize(args.output),'key':key_name,'old':old_desc,'new_len':len(vals),'values':vals,'seconds':time.time()-t0},indent=2))
if __name__=='__main__': main()
