#!/usr/bin/env python3
"""Replace same-shape tensors in a GGUF, optionally quantizing BF16 source data with ggml_quantize_chunk."""
import argparse, ctypes, json, mmap, os, struct, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

QT={0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),22:(256,82),23:(256,136),8:(32,34),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),29:(256,56),30:(1,2),41:(128,18),42:(64,18)}
TYPE_NAMES={'f32':0,'f16':1,'q4_0':2,'q4_1':3,'q5_0':6,'q5_1':7,'q8_0':8,'q2_K':10,'q3_K':11,'q4_K':12,'q5_K':13,'q6_K':14,'q8_K':15,'iq2_xxs':16,'iq2_xs':17,'iq3_xxs':18,'iq1_s':19,'iq4_nl':20,'iq3_s':21,'iq2_s':22,'iq4_xs':23,'i8':24,'i16':25,'i32':26,'i64':27,'f64':28,'iq1_m':29,'bf16':30,'q1_0':41,'q2_0':42}
for k,v in list(TYPE_NAMES.items()): TYPE_NAMES[k.upper()]=v

def align(x,a):return (x+a-1)//a*a
def rd(f,fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rds(f):return f.read(rd(f,'Q')).decode()
def skipv(f,t):
    if t in (0,1,7):f.seek(1,1)
    elif t in (2,3):f.seek(2,1)
    elif t in (4,5,6):f.seek(4,1)
    elif t==8:f.seek(rd(f,'Q'),1)
    elif t==9:
        st=rd(f,'I');n=rd(f,'Q')
        if st in (0,1,7):sz=1
        elif st in (2,3):sz=2
        elif st in (4,5,6):sz=4
        elif st in (10,11,12):sz=8
        elif st==8:
            for _ in range(n):f.seek(rd(f,'Q'),1)
            return
        else:raise ValueError(f'array element type {st}')
        f.seek(sz*n,1)
    elif t in (10,11,12):f.seek(8,1)
    else:raise ValueError(f'metadata type {t}')

def parse(path):
    f=open(path,'rb');assert f.read(4)==b'GGUF'
    ver=rd(f,'I');nt=rd(f,'Q');nk=rd(f,'Q');ms=f.tell();alignment=32
    for _ in range(nk):
        key=rds(f);typ=rd(f,'I')
        if key=='general.alignment' and typ==4:alignment=rd(f,'I')
        else:skipv(f,typ)
    me=f.tell();tensors=[]
    for _ in range(nt):
        name=rds(f);nd=rd(f,'I');dims=[rd(f,'Q') for _ in range(nd)];typ=rd(f,'I');off=rd(f,'Q')
        ne=1
        for d in dims:ne*=d
        if typ not in QT:raise ValueError(f'{name}: unsupported type {typ}')
        bs,nb=QT[typ]
        if ne%bs:raise ValueError(f'{name}: elements not divisible by block')
        tensors.append({'name':name,'dims':dims,'type':typ,'offset':off,'bytes':ne//bs*nb,'ne':ne})
    ie=f.tell();ds=align(ie,alignment);f.close()
    return ver,nt,nk,ms,me,alignment,tensors,ds

def ser_string(s):
    b=s.encode();return struct.pack('<Q',len(b))+b

def ser_tensor_info(t):
    out=bytearray(ser_string(t['name']));out+=struct.pack('<I',len(t['dims']))
    for d in t['dims']:out+=struct.pack('<Q',d)
    out+=struct.pack('<I',t['type']);out+=struct.pack('<Q',t['new_offset'])
    return bytes(out)

def copy_chunks(dst,src,n,pos,chunk=64*1024*1024):
    done=0
    while done<n:
        z=min(chunk,n-done);dst.write(src[pos+done:pos+done+z]);done+=z

PARSE_CACHE={}
def parse_cached(path):
    if path not in PARSE_CACHE: PARSE_CACHE[path]=parse(path)
    return PARSE_CACHE[path]

def tensor_data(path,t):
    ver,nt,nk,ms,me,alignment,ts,ds=parse_cached(path)
    for x in ts:
        if x['name']==t:
            f=open(path,'rb');f.seek(ds+x['offset']);data=f.read(x['bytes']);f.close();return data,x
    raise KeyError(t)

def read_imatrix_row(path,name):
    data,t=tensor_data(path,name+'.in_sum2')
    return np.frombuffer(data,dtype=np.float32).copy()

def quantize_bf16_to(src_bf16,dims,type_id,imatrix=None,threads=8):
    n_per_row=int(dims[0]);nrows=1
    for d in dims[1:]:nrows*=int(d)
    ne=nrows*n_per_row
    u16=np.frombuffer(src_bf16,dtype=np.uint16,count=ne)
    u32=u16.astype(np.uint32)<<16
    f32=u32.view(np.float32).copy()
    bs,nb=QT[type_id]
    if ne%bs:raise ValueError('element count not divisible by target block')
    out=np.empty(ne//bs*nb,dtype=np.uint8)
    lib=ctypes.CDLL('/home/ubuntu/build-llama-qwen4/bin/libggml-base.so')
    lib.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_float),ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.POINTER(ctypes.c_float)]
    lib.ggml_quantize_chunk.restype=ctypes.c_size_t
    imp=None
    if imatrix is not None:
        if len(imatrix)!=n_per_row:raise ValueError(f'imatrix len {len(imatrix)} != row width {n_per_row}')
        imatrix=np.ascontiguousarray(imatrix,dtype=np.float32);imp=imatrix.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    rowbytes=row_size(type_id,n_per_row)
    chunk_rows=max(bs//n_per_row if bs>=n_per_row else 1,4096)
    ranges=[];r=0
    while r<nrows:
        e=min(nrows,r+chunk_rows);ranges.append((r,e));r=e
    if threads<=1 or len(ranges)==1:
        # simpler exact slicing path for one chunk
        for a,b in ranges:
            nr=b-a;srcp=f32[a*n_per_row:b*n_per_row].ctypes.data_as(ctypes.POINTER(ctypes.c_float));dstp=ctypes.c_void_p(out.ctypes.data+a*rowbytes)
            got=lib.ggml_quantize_chunk(type_id,srcp,dstp,0,nr,n_per_row,imp)
            if got!=nr*rowbytes:raise RuntimeError('short quantization')
    else:
        def job(ab):
            a,b=ab;nr=b-a;srcp=f32[a*n_per_row:b*n_per_row].ctypes.data_as(ctypes.POINTER(ctypes.c_float));dstp=ctypes.c_void_p(out.ctypes.data+a*rowbytes)
            got=lib.ggml_quantize_chunk(type_id,srcp,dstp,0,nr,n_per_row,imp)
            if got!=nr*rowbytes:raise RuntimeError('short quantization')
        with ThreadPoolExecutor(threads) as ex:list(ex.map(job,ranges))
    return out.tobytes()

def row_size(type_id,n):
    bs,nb=QT[type_id]
    if n%bs:raise ValueError('row width not divisible by block')
    return n//bs*nb

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--spec',required=True);ap.add_argument('--threads',type=int,default=8)
    args=ap.parse_args();t0=time.time();spec=json.load(open(args.spec))
    ver,nt,nk,ms,me,alignment,tensors,ds=parse(args.input)
    replacements={}
    for ent in spec['replacements']:
        name=ent['name'];srcdata,st=tensor_data(ent['source_file'],ent.get('source_name',name))
        dims=ent.get('dims',st['dims'])
        if dims!=st['dims']:raise RuntimeError(f'{name}: source dims {st["dims"]} != requested {dims}')
        typ=TYPE_NAMES[ent['type']] if isinstance(ent['type'],str) else int(ent['type'])
        if ent.get('quantize')=='bf16':
            if st['type']!=30:raise RuntimeError(f'{name}: source type {st["type"]} is not BF16')
            im=None
            if 'imatrix_file' in ent:im=read_imatrix_row(ent['imatrix_file'],ent.get('imatrix_name',name))
            data=quantize_bf16_to(srcdata,dims,typ,im,args.threads)
        else:
            if st['type']!=typ:raise RuntimeError(f'{name}: source type {st["type"]} != replacement type {typ}')
            data=srcdata
        replacements[name]={'type':typ,'data':data,'bytes':len(data),'source_sha256':ent.get('source_sha256'),'new_name':ent.get('new_name',name),'dims':dims}
    missing=[x for x in replacements if not any(t['name']==x for t in tensors)]
    if missing:raise RuntimeError('missing tensors '+repr(missing))
    ordered=sorted(tensors,key=lambda x:x['offset']);expanded=[]
    for t in ordered:
        z=dict(t)
        if t['name'] in replacements:
            r=replacements[t['name']];z['name']=r.get('new_name',t['name']);z['dims']=r.get('dims',t['dims']);z['type']=r['type'];z['bytes']=r['bytes'];z['replacement']=r['data']
        expanded.append(z)
    names=[t['name'] for t in expanded]
    if len(names)!=len(set(names)):raise RuntimeError('replacement would create duplicate tensor names')
    rel=0
    for t in expanded:rel=align(rel,alignment);t['new_offset']=rel;rel+=t['bytes']
    sf=open(args.input,'rb');src=mmap.mmap(sf.fileno(),0,access=mmap.ACCESS_COPY)
    tmp=args.output+'.tmp'
    with open(tmp,'xb') as dst:
        dst.write(b'GGUF');dst.write(struct.pack('<IQQ',ver,nt,nk));copy_chunks(dst,src,me-ms,ms)
        for t in expanded:dst.write(ser_tensor_info(t))
        pad=align(dst.tell(),alignment)-dst.tell()
        if pad:dst.write(b'\0'*pad)
        cur=0
        for t in expanded:
            pad=t['new_offset']-cur
            if pad:dst.write(b'\0'*pad);cur+=pad
            if 'replacement' in t:dst.write(t['replacement'])
            else:copy_chunks(dst,src,t['bytes'],ds+t['offset'])
            cur+=t['bytes']
        pad=align(cur,alignment)-cur
        if pad:dst.write(b'\0'*pad)
    os.replace(tmp,args.output)
    print(json.dumps({'output':args.output,'size':os.path.getsize(args.output),'replaced':sorted(replacements),'seconds':time.time()-t0},indent=2))
if __name__=='__main__':main()
