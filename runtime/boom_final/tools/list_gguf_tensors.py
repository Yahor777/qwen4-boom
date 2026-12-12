#!/usr/bin/env python3
import struct, sys, json
TYPES=['Q4_0','Q4_1','Q5_0','Q5_1','Q8_0','Q8_1','Q2_K','Q3_K','Q4_K','Q5_K','Q6_K','Q8_K','IQ2_XXS','IQ2_XS','Q2_K_S','IQ3_XXS','IQ1_S','IQ4_NL','IQ3_S','IQ2_S','IQ4_XS','I8','I16','I32','I64','F16','F32','IQS','BF16','Q4_0_4_4','Q4_0_4_8','Q4_0_8_8','MXFP4','Q1_0']
# GGML type numbering in current ggml.h is not contiguously inferable from this list for legacy entries.
# The common quant types used here happen to match these explicit ids.
IDS={0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4', 41: 'Q1_0', 42: 'Q2_0', 43: 'F8_E4M3'}
GT={0:1,1:2,2:3,3:4,4:5,5:6,6:7,7:8,8:9,9:10}
def rd(f,fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rds(f):
 n=rd(f,'Q'); return f.read(n).decode('utf8')
def skipv(f,t):
 if t==0: f.seek(1,1)
 elif t==1: f.seek(1,1)
 elif t in (2,3): f.seek(2,1)
 elif t in (4,5): f.seek(4,1)
 elif t==7: f.seek(1,1)
 elif t==6: f.seek(4,1)
 elif t==10: f.seek(8,1)
 elif t==8: n=rd(f,'Q'); f.seek(n,1)
 elif t==9:
  st=rd(f,'I'); n=rd(f,'Q')
  if st==8: f.seek(sum(rd(f,'Q') for _ in range(n)),1) if False else None
  # arrays are rare in needed metadata; parse by recursive skip, strings included
  if st==8:
   for _ in range(n):
    ln=rd(f,'Q'); f.seek(ln,1)
  else:
   for _ in range(n): skipv(f,st)
 elif t==11: f.seek(8,1)
 elif t==12: f.seek(8,1)
 else: raise ValueError(('type',t))
def parse(p):
 f=open(p,'rb')
 assert f.read(4)==b'GGUF'
 ver=rd(f,'I'); nt=rd(f,'Q'); nk=rd(f,'Q')
 for _ in range(nk):
  k=rds(f); t=rd(f,'I'); skipv(f,t)
 out=[]
 for _ in range(nt):
  name=rds(f); nd=rd(f,'I'); dims=[rd(f,'Q') for _ in range(nd)]; typ=rd(f,'I'); off=rd(f,'Q')
  qs={10:(256,84),11:(256,110),12:(256,176),13:(256,226),14:(256,210),15:(256,292),16:(256,66),17:(256,82.25),18:(256,98),19:(256,50),20:(32,18),21:(256,110),22:(256,82.5),23:(32,20),29:(256,52),30:(1,2),34:(32,7),35:(256,66),39:(256,68),41:(128,18),42:(64,18),1:(1,2),0:(1,4)}
  bs,ts=qs.get(typ,(1,0)); ne=1
  for d in dims: ne*=d
  nbytes=int(ne*ts//bs) if ts else 0
  out.append(dict(name=name,dims=dims,type=IDS.get(typ,str(typ)),type_id=typ,offset=off,bytes=nbytes))
 return out
if __name__=='__main__':
 for p in sys.argv[1:]:
  print(json.dumps(parse(p)))
