import struct,json,sys
TN={0:'f32',1:'f16',2:'q4_0',3:'q4_1',6:'q5_0',7:'q5_1',8:'q8_0',9:'q8_1',10:'q2_K',11:'q3_K',12:'q4_K',13:'q5_K',14:'q6_K',15:'q8_K',16:'iq2_xxs',17:'iq2_xs',18:'iq3_xxs',19:'iq1_s',20:'iq4_nl',21:'iq3_s',22:'iq2_s',23:'iq4_xs',29:'iq1_m',30:'bf16',34:'tq1_0',35:'tq2_0',39:'mxfp4',40:'nvfp4',41:'q1_0',42:'q2_0'}
def load(p):
 f=open(p,'rb');magic,id=struct.unpack('<QQ',f.read(16));n,=struct.unpack('<Q',f.read(8));out={}
 for i in range(n):
  ln,=struct.unpack('<I',f.read(4));name=f.read(ln).decode();sz,=struct.unpack('<Q',f.read(8));choice,=struct.unpack('<i',f.read(4));minb,=struct.unpack('<f',f.read(4));maxb,=struct.unpack('<f',f.read(4));ne,=struct.unpack('<Q',f.read(8));cs=[]
  for j in range(sz):
   t,=struct.unpack('<i',f.read(4));bpw,=struct.unpack('<f',f.read(4));b,=struct.unpack('<Q',f.read(8));e,=struct.unpack('<d',f.read(8));cs.append({'type':TN.get(t,str(t)),'typei':t,'bpw':bpw,'bytes':b,'error':e})
  out[name]={'choice':choice,'min_bpw':minb,'max_bpw':maxb,'n_elements':ne,'candidates':cs}
 return out
if __name__=='__main__':
 d=load(sys.argv[1] if len(sys.argv)>1 else '/home/ubuntu/models/autoexperts_target.bpwstate')
 for name in sys.argv[2:] or ['output.weight','blk.10.ffn_down_exps.weight','blk.10.ffn_gate_exps.weight','blk.10.attn_output.weight']:
  x=d.get(name);print('\n',name,'ne',x and x['n_elements'])
  if x:
   for c in x['candidates']:print(c)
