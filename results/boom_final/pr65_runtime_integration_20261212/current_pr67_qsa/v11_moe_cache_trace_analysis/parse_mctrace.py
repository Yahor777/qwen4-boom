import struct,sys,json,hashlib,os

def parse(path):
 b=open(path,'rb').read();o=0
 def rd(fmt):
  nonlocal o
  n=struct.calcsize(fmt);v=struct.unpack_from(fmt,b,o);o+=n;return v if len(v)>1 else v[0]
 assert b[:4]==b'MCT1';o=4
 nl,nu,ng=rd('<III');groups=[]
 for _ in range(ng):
  gid,ne,nlayers=rd('<III');layers=list(rd('<'+'I'*nlayers));split,split_sum=rd('<dd');ghb,dhb,align=rd('<QQQ');nt=rd('<I');sizes=list(rd('<'+'Q'*nt));groups.append(dict(id=gid,n_expert=ne,layers=layers,split=split,split_sum=split_sum,group_host_bytes=ghb,device_host_bytes=dhb,align=align,tensor_expert_bytes=sizes))
 recs=[]
 while o+12<=len(b):
  il,nused,nids=rd('<iii');ids=list(rd('<'+'i'*nids));recs.append(dict(layer=il,n_used=nused,n_ids=nids,ids=ids))
 return dict(n_layer=nl,n_expert_used=nu,n_group=ng,groups=groups,records=recs,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))

def summarize(t):
 idsflat=[]
 firstdiff=None
 layerstats={}
 for i,r in enumerate(t['records']):
  idsflat.extend(r['ids'])
  st=layerstats.setdefault(r['layer'],{'records':0,'ids':0,'unique':set()})
  st['records']+=1;st['ids']+=len(r['ids']);st['unique'].update(r['ids'])
 return {'records':len(t['records']),'total_ids':len(idsflat),'unique_ids':len(set(idsflat)),'sha256':t['sha256'],'bytes':t['bytes'],'layers':{str(k):{'records':v['records'],'ids':v['ids'],'unique_ids':len(v['unique'])} for k,v in sorted(layerstats.items())}}
if __name__=='__main__':
 ts=[parse(p) for p in sys.argv[1:]]
 print(json.dumps([summarize(t) for t in ts],indent=2))
 if len(ts)==2:
  a,b=ts;fd=None
  for i,(ra,rb) in enumerate(zip(a['records'],b['records'])):
   if (ra['layer'],ra['n_used'],ra['ids'])!=(rb['layer'],rb['n_used'],rb['ids']):
    n=min(len(ra['ids']),len(rb['ids']));pos=next((j for j in range(n) if ra['ids'][j]!=rb['ids'][j]),n if len(ra['ids'])!=len(rb['ids']) else None)
    fd={'record':i,'layer_a':ra['layer'],'layer_b':rb['layer'],'id_pos':pos,'id_a':ra['ids'][pos] if pos is not None and pos<len(ra['ids']) else None,'id_b':rb['ids'][pos] if pos is not None and pos<len(rb['ids']) else None,'nids_a':len(ra['ids']),'nids_b':len(rb['ids'])}
    break
  same=len(a['records'])==len(b['records']) and fd is None
  print('TRACE_COMPARE '+json.dumps({'identical_records':same,'records_a':len(a['records']),'records_b':len(b['records']),'first_difference':fd}))
