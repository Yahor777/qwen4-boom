#!/usr/bin/env python3
"""Copy a GGUF while removing blk.40/NextN tensors, producing the no-NextN target trunk."""
import argparse,mmap,os,struct
from make_hybrid_ple_gguf import QT,align,parse,ser_tensor_info,copy_chunks,ser_string


def strip_trunk_metadata(src,ms,me):
    raw=src[ms:me]
    scalar_sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    array_sizes=scalar_sizes
    out=bytearray(); last=0; pos=0
    def u32at(p): return struct.unpack_from('<I',raw,p)[0]
    def u64at(p): return struct.unpack_from('<Q',raw,p)[0]
    def skip_value(t,p):
        if t in scalar_sizes: return p+scalar_sizes[t]
        if t==8:
            n=u64at(p); return p+8+n
        if t==9:
            et=u32at(p); n=u64at(p+4); q=p+12
            if et==8:
                for _ in range(n):
                    ln=u64at(q); q+=8+ln
                return q
            if et not in array_sizes: raise RuntimeError(f'unsupported array element type {et}')
            return q+array_sizes[et]*n
        raise RuntimeError(f'unsupported metadata type {t}')
    nk=u64at(raw,16) if False else None
    # Metadata count is not stored inside this byte range; scan until the range end.
    while pos<len(raw):
        start=pos
        klen=u64at(pos); pos+=8
        key=raw[pos:pos+klen].decode(); pos+=klen
        typ=u32at(pos); pos+=4
        vpos=pos
        end=skip_value(typ,vpos)
        replacement=None
        if key=='qwen4exp.block_count' and typ==4 and u32at(vpos)==41:
            replacement=ser_string(key)+struct.pack('<II',typ,40)
        elif key=='qwen4exp.nextn_predict_layers' and typ==4 and u32at(vpos)!=0:
            replacement=ser_string(key)+struct.pack('<II',typ,0)
        elif key in ('qwen4exp.attention.recurrent_layers','qwen4exp.attention.compress_ratios') and typ==9:
            et=u32at(vpos); n=u64at(vpos+4); esz=array_sizes[et]
            if n==41:
                vals=raw[vpos+12:vpos+12+esz*40]
                replacement=ser_string(key)+struct.pack('<IIQ',typ,et,40)+vals
        if replacement is not None:
            out+=raw[last:start]; out+=replacement; last=end
        pos=end
    out+=raw[last:]
    return bytes(out)

def find_scalar_u32(path,wanted):
 f=open(path,'rb')
 assert f.read(4)==b'GGUF'
 rd=lambda fmt: struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
 ver=rd('I'); nt=rd('Q'); nk=rd('Q')
 def rds():
  n=rd('Q'); return f.read(n).decode()
 def skipv(t):
  if t in (0,1,7): f.seek(1,1)
  elif t in (2,3): f.seek(2,1)
  elif t in (4,5,6): f.seek(4,1)
  elif t==8: f.seek(rd('Q'),1)
  elif t==9:
   st=rd('I'); n=rd('Q')
   for _ in range(n): skipv(st)
  elif t in (10,11,12): f.seek(8,1)
  else: raise ValueError(f'metadata type {t}')
 for _ in range(nk):
  key=rds(); typ=rd('I'); pos=f.tell()
  if key==wanted:
   if typ!=4: raise RuntimeError(f'{wanted} is not scalar uint32')
   return pos,rd('I')
  skipv(typ)
 f.close()
 return None,None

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
  meta=strip_trunk_metadata(src,ms,me)
  dst.write(meta)
  for t in ordered: dst.write(ser_tensor_info(t))
  pad=align(dst.tell(),alignment)-dst.tell()
  if pad: dst.write(b'\0'*pad)
  cur=0
  for t in ordered:
   pad=t['new_offset']-cur
   if pad: dst.write(b'\0'*pad); cur+=pad
   copy_chunks(dst,src,t['bytes'],data_start+t['offset']); cur+=t['bytes']
  final_pad=align(cur,alignment)-cur
  if final_pad: dst.write(b'\0'*final_pad)
 os.replace(args.output+'.tmp',args.output)
 print({'output':args.output,'size':os.path.getsize(args.output),'tensors':len(ordered),'removed_nextn_tensors':removed})
if __name__=='__main__': main()
