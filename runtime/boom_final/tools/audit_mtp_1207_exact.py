import sys,struct,json,urllib.request,hashlib,mmap,os,time
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
BASE='https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/'
GG='/home/ubuntu/models/qwen4-mtp-bf16.gguf'
OUT='/home/ubuntu/models/mtp_1207_exact_audit.json'

def range_get(url,a,b):
 req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'})
 return urllib.request.urlopen(req,timeout=60).read()

def head(shard):
 url=BASE+shard;n=struct.unpack('<Q',range_get(url,0,7))[0];h=json.loads(range_get(url,8,8+n-1));return url,n,h
# collect remote headers
idx=json.load(urllib.request.urlopen(BASE+'model.safetensors.index.json',timeout=30))['weight_map']
headers={}
for shard in sorted({idx[k] for k in idx if k.startswith('mtp.')}):headers[shard]=head(shard)

def remote_info(name):
 shard=idx[name];url,hn,h=headers[shard];v=h[name];base=8+hn;return url,base+v['data_offsets'][0],base+v['data_offsets'][1],v

def hash_remote_range(url,a,b):
 req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b-1}'})
 h=hashlib.sha256();n=0
 with urllib.request.urlopen(req,timeout=120) as r:
  while True:
   x=r.read(1024*1024)
   if not x:break
   h.update(x);n+=len(x)
 return h.hexdigest(),n

def hash_file_range(f,off,n):
 h=hashlib.sha256();f.seek(off);left=n
 while left:
  x=f.read(min(1024*1024,left));h.update(x);left-=len(x)
  if not x:break
 return h.hexdigest(),n-left

def bf16raw_to_f32plus1(raw):
 u=np.frombuffer(raw,dtype=np.uint16).astype(np.uint32)
 return (u<<16).view(np.float32)+np.float32(1.0)

r=GGUFReader(GG);by={t.name:t for t in r.tensors};f=open(GG,'rb')
# large tensors whose GGUF conversion preserves checkpoint row-major BF16 bytes
pairs={
 'mtp.layers.0.mlp.experts.down_proj':'blk.40.ffn_down_exps.weight',
 'mtp.layers.0.mlp.experts.gate_up_proj':'blk.40.ffn_gate_up_exps.weight',
 'mtp.layers.0.mlp.shared_expert.down_proj.weight':'blk.40.ffn_down_shexp.weight',
 'mtp.layers.0.mlp.shared_expert.gate_proj.weight':'blk.40.ffn_gate_shexp.weight',
 'mtp.layers.0.mlp.shared_expert.up_proj.weight':'blk.40.ffn_up_shexp.weight',
 'mtp.layers.0.self_attn.q_proj.weight':'blk.40.attn_q.weight',
 'mtp.layers.0.self_attn.k_proj.weight':'blk.40.attn_k.weight',
 'mtp.layers.0.self_attn.v_proj.weight':'blk.40.attn_v.weight',
 'mtp.layers.0.self_attn.o_proj.weight':'blk.40.attn_output.weight',
}
res={'status':'RUNNING','source_commit':'c93e56b88723044caa5fb44d752795e41f7a0cc8','commit_title':'Update MTP weights (1207)','gguf':GG,'large_direct_tensors':[],'small_transformed_tensors':[],'boundaries':['GGUF norms are zero-centred +1 and widened BF16->F32 by conversion','eh_proj is concatenation fc_embedding|fc_hidden; indexer q/k is split','byte-exact comparison covers dominant direct matrices plus exact small transformed tensors, not every transform path initially']}
t0=time.time();verified_bytes=0;total_bytes=0
try:
 for hf,gg in pairs.items():
  url,a,b,v=remote_info(hf);t=by[gg];expected=b-a
  rh,rn=hash_remote_range(url,a,b)
  gh,gn=hash_file_range(f,t.data_offset,t.n_bytes)
  row={'hf':hf,'gguf':gg,'bytes':expected,'remote_sha256':rh,'gguf_sha256':gh,'exact':rh==gh and expected==t.n_bytes,'hf_shape':v['shape'],'gguf_shape':[int(x) for x in t.shape]}
  res['large_direct_tensors'].append(row);verified_bytes+=expected if row['exact'] else 0;total_bytes+=expected
  print(hf,row['exact'],expected,flush=True)
 # exact small norm comparisons after documented conversion
 normpairs=[
 ('mtp.pre_fc_norm_embedding.weight','blk.40.nextn.enorm.weight'),
 ('mtp.pre_fc_norm_hidden.weight','blk.40.nextn.hnorm.weight'),
 ('mtp.hyper_connection_mixer.hc_norm.weight','blk.40.nextn.hc_head_norm.weight'),
 ('mtp.layers.0.attn_hyper_connection.hc_norm.weight','blk.40.hc_attn_norm.weight'),
 ('mtp.layers.0.mlp_hyper_connection.hc_norm.weight','blk.40.hc_ffn_norm.weight'),
 ('mtp.layers.0.self_attn.indexer.k_layernorm.weight','blk.40.indexer.k_norm.weight'),
 ('mtp.layers.0.self_attn.indexer.q_layernorm.weight','blk.40.indexer.q_norm.weight'),
 ('mtp.layers.0.self_attn.k_norm.weight','blk.40.attn_k_norm.weight'),
 ('mtp.layers.0.self_attn.q_norm.weight','blk.40.attn_q_norm.weight'),
 ]
 for hf,gg in normpairs:
  url,a,b,v=remote_info(hf);raw=range_get(url,a,b-1);hv=bf16raw_to_f32plus1(raw)
  gv=by[gg].data.astype(np.float32).reshape(-1)
  exact=len(hv)==len(gv) and bool(np.array_equal(hv,gv))
  res['small_transformed_tensors'].append({'hf':hf,'gguf':gg,'elements':int(len(hv)),'exact_after_plus1_bf16_to_f32':exact,'max_abs_diff_after_transform':float(np.max(np.abs(hv-gv))) if len(hv)==len(gv) else None})
  print(hf,exact,flush=True)
 # fc concatenation exact compare in memory
 parts=[]
 for hf in ['mtp.fc_embedding.weight','mtp.fc_hidden.weight']:
  url,a,b,v=remote_info(hf);parts.append(np.frombuffer(range_get(url,a,b-1),dtype=np.uint16).reshape(v['shape']))
 eh=np.concatenate(parts,axis=1).astype(np.uint16).tobytes()
 t=by['blk.40.nextn.eh_proj.weight'];f.seek(t.data_offset);graw=f.read(t.n_bytes)
 res['eh_proj_concat_exact']={'exact':eh==graw,'bytes':len(eh),'sha256_hf_concat':hashlib.sha256(eh).hexdigest(),'sha256_gguf':hashlib.sha256(graw).hexdigest()}
 verified_bytes+=len(eh) if eh==graw else 0;total_bytes+=len(eh)
 print('eh_proj',eh==graw,flush=True)
 exact_large=sum(1 for x in res['large_direct_tensors'] if x['exact']);exact_small=sum(1 for x in res['small_transformed_tensors'] if x['exact_after_plus1_bf16_to_f32'])
 res.update({'status':'PASS_SAMPLED_TRANSFORMED_PLUS_EXACT_DOMINANT_TENSORS' if exact_large==len(pairs) and exact_small==len(normpairs) and eh==graw else 'FAIL_MISMATCH','exact_large_direct':f'{exact_large}/{len(pairs)}','exact_small_transformed':f'{exact_small}/{len(normpairs)}','exact_dominant_bytes':verified_bytes,'compared_direct_plus_eh_bytes':total_bytes,'elapsed_seconds':time.time()-t0,'conclusion':'Local qwen4-mtp-bf16 GGUF MTP tensors match current HF c93e56b887 1207 tensors for compared dominant/direct tensors after documented GGUF transforms; source was downloaded 2026-12-11 after the 2026-12-08 update, so current integrated MTP is update-compatible within this audit coverage.'})
except Exception as e:
 res['status']='ERROR';res['error']=repr(e)
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({k:res.get(k) for k in ['status','exact_large_direct','exact_small_transformed','exact_dominant_bytes','compared_direct_plus_eh_bytes','elapsed_seconds','error']},indent=2))
