import sys,json,hashlib,os
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
import repack_expert_q2k as r
src,dst=sys.argv[1],sys.argv[2]
layer=int(sys.argv[3]) if len(sys.argv)>3 else 0
def parse(p):
 f=open(p,'rb');h=r.read_header(f);ts=h['tensors'];align=32;ds=((h['header_end']+align-1)//align)*align
 return f,h,ts,ds
f1,h1,t1,ds1=parse(src);f2,h2,t2,ds2=parse(dst)
out={'schema':'qwen4boom.q2k-repack-verification.v1','status':'PASS','source_gguf':src,'repacked_gguf':dst,'layer':layer,'bad':[],'ncompared':0,'bytes_compared':0,'kv_equal':h1['kv_bytes']==h2['kv_bytes']}
m1={x['name']:x for x in t1};m2={x['name']:x for x in t2}
if sorted(m1)!=sorted(m2):out['status']='FAIL';out['bad'].append('tensor-name-set')
targets={f'blk.{layer}.ffn_gate_up_exps.weight',f'blk.{layer}.ffn_down_exps.weight'}
for n in sorted(m1):
 a,b=m1[n],m2[n]
 if a['dims']!=b['dims']:out['bad'].append([n,'dims'])
 if n in targets:
  if a['type']!=11 or b['type']!=10:out['bad'].append([n,'type',a['type'],b['type']])
  continue
 if a['type']!=b['type']:out['bad'].append([n,'type',a['type'],b['type']])
 nb=r.tensor_nbytes(a)
 def sha_at(f,off,nbytes):
  f.seek(off);h=hashlib.sha256();left=nbytes
  while left:
   x=f.read(min(16*1024*1024,left))
   if not x:break
   h.update(x);left-=len(x)
  return h.hexdigest(),left
 ha,ra=sha_at(f1,ds1+a['offset'],nb);hb,rb=sha_at(f2,ds2+b['offset'],nb)
 out['ncompared']+=1;out['bytes_compared']+=nb
 if ha!=hb or ra or rb:out['bad'].append([n,'payload'])
if out['bad']:out['status']='FAIL'
print(json.dumps(out,indent=2))
