# PLE hash-row access frequency distribution over corpus
# hash: mixed = XOR_j token[p-j]*mult[j]; row = mixed % vocab[h] + offset[h]
import numpy as np, json, time
t0=time.time()
import gguf
base = '/home/ubuntu/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/'
r = gguf.GGUFReader(base + 'UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf')
md = {f.name: f for f in r.fields.values()}
keys = [k for k in md if 'ple' in k.lower() or 'ngram' in k.lower()]
print('ple metadata keys:', keys, flush=True)
def getarr(k):
    f = md.get(k)
    if f is None: return None
    return list(f.parts[-1]) if len(f.parts) else None
import re
cfg = {}
for k in keys:
    short = k.split('.')[-1]
    vals = md[k].parts
    arr = [int(v) for v in vals[-1].tolist()] if hasattr(vals[-1],'tolist') else [int(v) for v in vals[-1]]
    cfg[short] = arr if len(arr)>1 else arr[0]
print(json.dumps(cfg)[:500], flush=True)
json.dump(cfg, open('/tmp/ple_cfg.json','w'))
