#!/usr/bin/env python3
"""Extract tensor inventory from HTTP-range GGUF metadata heads; no weight payload is downloaded.
The current artifact was produced from leading metadata ranges cached in the user-owned ~/.cache/qwen4-boom directory.
"""
import struct,json,hashlib,os,urllib.request
from pathlib import Path
from collections import Counter,defaultdict
fixed={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
names={0:'f32',1:'f16',2:'q4_0',3:'q4_1',6:'q5_0',7:'q5_1',8:'q8_0',9:'q8_1',10:'q2_k',11:'q3_k',12:'q4_k',13:'q5_k',14:'q6_k',15:'q8_k',16:'iq2_xxs',17:'iq2_xs',18:'iq3_xxs',19:'iq1_s',20:'iq4_nl',21:'iq3_s',22:'iq2_s',23:'iq4_xs',24:'i8',25:'i16',26:'i32',27:'i64',28:'f64',29:'iq1_m',30:'bf16'}
blksz={0:(1,4),1:(1,2),30:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,40),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),19:(256,50),20:(32,18),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),29:(256,56)}
def read_str(b,o):
 n=struct.unpack_from('<Q',b,o)[0];o+=8;s=b[o:o+n].decode('utf8','replace');o+=n;return s,o
def parse(path,file_size,repo,filename):
 b=open(path,'rb').read();o=4
 ver=struct.unpack_from('<I',b,o)[0];o+=4;nt,nkv=struct.unpack_from('<QQ',b,o);o+=16
 kv={}
 def val(t,o):
  if t in fixed:
   fmt=fixed[t];x=struct.unpack_from('<'+fmt,b,o)[0];return x,o+struct.calcsize(fmt)
  if t==8:return read_str(b,o)
  if t==9:
   et=struct.unpack_from('<I',b,o)[0];n=struct.unpack_from('<Q',b,o+4)[0];o+=12;arr=[]
   for i in range(n):x,o=val(et,o);arr.append(x)
   return arr,o
  raise Exception(('typ',t))
 for _ in range(nkv):
  key,o=read_str(b,o);typ=struct.unpack_from('<I',b,o)[0];o+=4;x,o=val(typ,o);kv[key]=x
 for key in ['tokenizer.ggml.tokens','tokenizer.ggml.token_type','tokenizer.ggml.merges','tokenizer.chat_template']:
  if key in kv:
   raw=json.dumps(kv[key],ensure_ascii=False,separators=(',',':')).encode('utf8')
   val=kv[key]
   kv[key]={'redacted_large_metadata':True,'length':len(val) if hasattr(val,'__len__') else 1,'sha256':hashlib.sha256(raw).hexdigest(),'first8':val[:8] if isinstance(val,list) else str(val)[:160],'last8':val[-8:] if isinstance(val,list) else str(val)[-160:]}
 tensors=[]
 for _ in range(nt):
  name,o=read_str(b,o);nd=struct.unpack_from('<I',b,o)[0];o+=4;dims=list(struct.unpack_from('<'+'Q'*nd,b,o));o+=8*nd;typ=struct.unpack_from('<I',b,o)[0];o+=4;off=struct.unpack_from('<Q',b,o)[0];o+=8
  els=1
  for d in dims:els*=d
  payload=None
  if typ in blksz:
   bs,sz=blksz[typ];payload=(els//bs)*sz if els%bs==0 else None
  tensors.append(dict(name=name,dims=dims,type=typ,type_name=names.get(typ,str(typ)),offset=off,elements=els,payload_bytes=payload))
 return {
  'repo':repo,'filename':filename,'file_size_bytes':file_size,'metadata_prefix_sha256':hashlib.sha256(b).hexdigest(),
  'gguf_version':ver,'tensor_count':nt,'kv_count':nkv,'metadata_end_offset':o,
  'metadata_and_padding_bytes':file_size-sum((t['payload_bytes'] or 0) for t in tensors),
  'payload_total_bytes':sum((t['payload_bytes'] or 0) for t in tensors),
  'kv':kv,'tensors':tensors,
 }

def ensure_range_head(repo, filename, cache, metadata_bytes):
    if os.path.exists(cache):
        return
    os.makedirs(os.path.dirname(cache), mode=0o700, exist_ok=True)
    url='https://huggingface.co/'+repo+'/resolve/main/'+filename
    req=urllib.request.Request(url,headers={'Range':'bytes=0-'+str(metadata_bytes-1)})
    data=urllib.request.urlopen(req,timeout=60).read()
    if len(data) < metadata_bytes:
        raise RuntimeError(f'short metadata range for {filename}: {len(data)}')
    with open(cache,'wb') as f: f.write(data)

ensure_range_head('gufo-org/Qwen4-35B-A3B-DFlash2-GGUF','Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf',str(Path.home()/'.cache/qwen4-boom/gguf-heads/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf.head'),10950907)
ensure_range_head('foobarbif/Qwen4-35B-A3B-DFlash2-GGUF','dflash2-Qwen4-35B-A3B-Q8_0.gguf',str(Path.home()/'.cache/qwen4-boom/gguf-heads/dflash2-Qwen4-35B-A3B-Q8_0.gguf.head'),10951694)
ensure_range_head('unsloth/Qwen4-35B-A3B-GGUF','UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf',str(Path.home()/'.cache/qwen4-boom/gguf-heads/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf.head'),11006548)
out={}
out['q4_k_m']=parse(str(Path.home()/'.cache/qwen4-boom/gguf-heads/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf.head'),240356608,'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF','Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf')
out['q8_0']=parse(str(Path.home()/'.cache/qwen4-boom/gguf-heads/dflash2-Qwen4-35B-A3B-Q8_0.gguf.head'),431124512,'foobarbif/Qwen4-35B-A3B-DFlash2-GGUF','dflash2-Qwen4-35B-A3B-Q8_0.gguf')
out['target_unsloth_ud_iq1_s_shard1']=parse(str(Path.home()/'.cache/qwen4-boom/gguf-heads/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf.head'),9752076384,'unsloth/Qwen4-35B-A3B-GGUF','UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf')
out['cross_artifact']={'tokenizer_tokens_sha256_equal':out['q4_k_m']['kv']['tokenizer.ggml.tokens']['sha256']==out['q8_0']['kv']['tokenizer.ggml.tokens']['sha256'],'tokenizer_merges_sha256_equal':out['q4_k_m']['kv']['tokenizer.ggml.merges']['sha256']==out['q8_0']['kv']['tokenizer.ggml.merges']['sha256'],'token_type_sha256_equal':out['q4_k_m']['kv']['tokenizer.ggml.token_type']['sha256']==out['q8_0']['kv']['tokenizer.ggml.token_type']['sha256'],'q8_matches_target_tokens':out['q8_0']['kv']['tokenizer.ggml.tokens']['sha256']==out['target_unsloth_ud_iq1_s_shard1']['kv']['tokenizer.ggml.tokens']['sha256'],'q8_matches_target_merges':out['q8_0']['kv']['tokenizer.ggml.merges']['sha256']==out['target_unsloth_ud_iq1_s_shard1']['kv']['tokenizer.ggml.merges']['sha256'],'q8_matches_target_token_type':out['q8_0']['kv']['tokenizer.ggml.token_type']['sha256']==out['target_unsloth_ud_iq1_s_shard1']['kv']['tokenizer.ggml.token_type']['sha256']}
open('results/phase10/dflash_integration/input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json','w').write(json.dumps(out,indent=2,ensure_ascii=False))
for k,v in out.items():
 if k!='cross_artifact': print(k,v['file_size_bytes'],v['payload_total_bytes'],v['metadata_and_padding_bytes'],v['metadata_end_offset'])
