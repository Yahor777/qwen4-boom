import sys,json,re,urllib.request
from pathlib import Path
REPO_ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO_ROOT/'src'))
from qwen4boom.hf_stream import HfStreamingCheckpoint
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
REV='e45bb9529f2e6c3f4c2c91984926a3e1619f296d'
ck=HfStreamingCheckpoint('Qwen/Qwen4-35B-A3B',revision=REV,cache_dir=REPO_ROOT/'data'/'hf_cache_phase3')
ts=ck.tensors()

def cat(n):
    if n.startswith('model.visual.') or n.startswith('visual.'): return 'vision'
    if 'ngram_embedding.shard_' in n: return 'ple_table'
    if '.ple.' in n: return 'ple_projections_metadata'
    if n.startswith('mtp.layers.0.mlp.experts.'): return 'mtp_routed_experts'
    if n.startswith('mtp.'): return 'mtp_nonexpert'
    if '.mlp.experts.gate_up_proj' in n or '.mlp.experts.down_proj' in n: return 'main_routed_experts'
    if n=='model.language_model.embed_tokens.weight': return 'token_embedding'
    if n=='lm_head.weight': return 'lm_head'
    if '.linear_attn.' in n: return 'linear_attention'
    if '.self_attn.' in n: return 'full_attention_indexer'
    if '.mlp.shared_expert' in n: return 'shared_experts'
    if '.mlp.gate.weight' in n: return 'routers'
    if 'hyper_connection' in n or '.hc_norm.' in n: return 'hyper_connections'
    return 'other'

agg=defaultdict(lambda:{'tensors':0,'params':0,'bytes':0})
for n,t in ts.items():
    c=cat(n);agg[c]['tensors']+=1;agg[c]['params']+=t.numel;agg[c]['bytes']+=t.nbytes

def one(f):
    try:return f,ck.file_size(f)
    except Exception as e:return f,None
files=sorted(set(t.file for t in ts.values()))
with ThreadPoolExecutor(max_workers=8) as ex:sizes=dict(ex.map(one,files))
header_total=sum(8+t.header_len for t in ts.values()) # double-counts per tensor incorrectly; compute per file actual separately below
perfile=defaultdict(lambda:{'payload':0,'header_len':0})
for n,t in ts.items():
    perfile[t.file]['payload']+=t.nbytes;perfile[t.file]['header_len']=t.header_len
phys=sum(v for v in sizes.values() if v is not None)
res={
 'revision':REV,'tensor_count':len(ts),'payload_bytes':sum(t.nbytes for t in ts.values()),'param_count':sum(t.numel for t in ts.values()),
 'categories':dict(sorted(agg.items())),'file_count':len(files),'physical_file_bytes_head':phys,
 'physical_minus_payload':phys-sum(t.nbytes for t in ts.values()),
 'file_sizes':sizes,
 'perfile':dict(perfile),
 'index_total_size':ck.index().get('metadata',{}).get('total_size') or ck.index().get('total_size')
}
print(json.dumps(res,indent=2,sort_keys=True))
outpath=Path(__file__).with_name('inventory.json')
open(outpath,'w').write(json.dumps(res,indent=2,sort_keys=True))
