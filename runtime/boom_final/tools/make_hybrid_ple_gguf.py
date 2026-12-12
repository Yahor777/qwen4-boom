#!/usr/bin/env python3
"""Replace per_layer_token_embd.weight in a quantized GGUF with a QPLEH01 packed I8 blob."""
import argparse,mmap,os,struct

# (block elements, byte numerator, byte denominator) for types in current Qwen4-Boom artifacts
QT={
 0:(1,4,1),1:(1,2,1),10:(256,84,1),11:(256,110,1),12:(256,144,1),13:(256,176,1),14:(256,210,1),15:(256,292,1),
 16:(256,66,1),17:(256,329,4),18:(256,98,1),19:(256,50,1),20:(32,18,1),21:(256,110,1),22:(256,165,2),23:(32,20,1),
 8:(32,34,1),24:(1,1,1),25:(1,2,1),26:(1,4,1),27:(1,8,1),28:(1,8,1),29:(256,52,1),30:(1,2,1),41:(128,18,1),42:(64,18,1),
}

def align(x,a): return (x+a-1)//a*a
def rd(f,fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rds(f):
 n=rd(f,'Q'); return f.read(n).decode()
def skipv(f,t):
 if t in (0,1,7): f.seek(1,1)
 elif t in (2,3): f.seek(2,1)
 elif t in (4,5,6): f.seek(4,1)
 elif t==8:
  n=rd(f,'Q'); f.seek(n,1)
 elif t==9:
  st=rd(f,'I'); n=rd(f,'Q')
  for _ in range(n): skipv(f,st)
 elif t in (10,11,12): f.seek(8,1)
 else: raise ValueError(f'metadata type {t}')
def parse(path):
 f=open(path,'rb')
 assert f.read(4)==b'GGUF'
 ver=rd(f,'I'); nt=rd(f,'Q'); nk=rd(f,'Q'); meta_start=f.tell(); alignment=32
 for _ in range(nk):
  key=rds(f); typ=rd(f,'I')
  if key=='general.alignment' and typ==4: alignment=rd(f,'I')
  else: skipv(f,typ)
 meta_end=f.tell(); tensors=[]
 for _ in range(nt):
  name=rds(f); nd=rd(f,'I'); dims=[rd(f,'Q') for _ in range(nd)]; typ=rd(f,'I'); off=rd(f,'Q')
  if typ not in QT: raise ValueError(f'{name}: unsupported ggml type {typ}')
  ne=1
  for d in dims: ne*=d
  bs,num,den=QT[typ]
  assert ne%bs==0,(name,ne,bs)
  nbytes=ne//bs*num//den
  assert ne//bs*num%den==0,(name,typ,ne)
  tensors.append(dict(name=name,dims=dims,type=typ,offset=off,bytes=nbytes))
 info_end=f.tell(); data_start=align(info_end,alignment); f.close()
 return ver,nt,nk,meta_start,meta_end,alignment,tensors,data_start
def ser_string(s):
 b=s.encode(); return struct.pack('<Q',len(b))+b
def ser_tensor_info(t):
 out=bytearray(ser_string(t['name'])); out+=struct.pack('<I',len(t['dims']))
 for d in t['dims']: out+=struct.pack('<Q',d)
 out+=struct.pack('<I',t['type']); out+=struct.pack('<Q',t['new_offset']); return bytes(out)
def copy_chunks(dst,src,n,src_pos,chunk=64*1024*1024):
 pos=0
 while pos<n:
  z=min(chunk,n-pos); dst.write(src[src_pos+pos:src_pos+pos+z]); pos+=z

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('input'); ap.add_argument('packed_blob'); ap.add_argument('output'); args=ap.parse_args()
 ver,nt,nk,ms,me,alignment,tensors,data_start=parse(args.input)
 packed_size=os.path.getsize(args.packed_blob)
 names=[t['name'] for t in tensors]
 assert 'per_layer_token_embd.weight' in names
 assert 'per_layer_token_embd.packed' not in names
 keep=[t for t in tensors if t['name']!='per_layer_token_embd.weight']
 ordered=sorted(keep,key=lambda t:t['offset'])
 rel=0
 for t in ordered:
  rel=align(rel,alignment); t['new_offset']=rel; rel+=t['bytes']
 rel=align(rel,alignment)
 packed={'name':'per_layer_token_embd.packed','dims':[packed_size],'type':24,'offset':rel,'new_offset':rel,'bytes':packed_size}
 src_file=open(args.input,'rb'); src=mmap.mmap(src_file.fileno(),0,access=mmap.ACCESS_COPY)
 blob_file=open(args.packed_blob,'rb'); blob=mmap.mmap(blob_file.fileno(),0,access=mmap.ACCESS_COPY)
 with open(args.output+'.tmp','wb') as dst:
  dst.write(b'GGUF'); dst.write(struct.pack('<IQQ',ver,nt,nk))
  copy_chunks(dst,src,me-ms,ms)
  for t in ordered: dst.write(ser_tensor_info(t))
  dst.write(ser_tensor_info(packed))
  pad=align(dst.tell(),alignment)-dst.tell()
  if pad: dst.write(b'\0'*pad)
  cur=0
  for t in ordered:
   pad=t['new_offset']-cur
   if pad: dst.write(b'\0'*pad); cur+=pad
   copy_chunks(dst,src,t['bytes'],data_start+t['offset']); cur+=t['bytes']
  pad=packed['new_offset']-cur
  if pad: dst.write(b'\0'*pad); cur+=pad
  copy_chunks(dst,blob,packed_size,0); cur+=packed_size
 os.replace(args.output+'.tmp',args.output)
 print({'output':args.output,'size':os.path.getsize(args.output),'packed_size':packed_size,'tensors':nt})
if __name__=='__main__': main()
