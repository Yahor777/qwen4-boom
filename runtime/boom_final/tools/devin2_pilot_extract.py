#!/usr/bin/env python3
"""Extract per-layer expert weights + router from verified BF16 GGUF for pilot layers.
Saves torch bundle per layer: gate/up/down [256,...] bf16, router f32.
"""
import sys, glob, numpy as np, torch, json, hashlib
sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader

OUT = '/home/ubuntu/work/devin2/pilot'
import os; os.makedirs(OUT, exist_ok=True)
base = glob.glob('/home/ubuntu/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/')[0]
LAYERS = {0:1, 10:1, 20:2, 39:3}  # layer -> shard guess; verify by presence
man = {'layers': {}}
for layer in [0, 10, 20, 39]:
    found = None
    for shard in [1,2,3]:
        gg = base+f'Qwen4-35B-A3B-BF16-0000{shard}-of-00003.gguf'
        r = GGUFReader(gg)
        td = {t.name:t for t in r.tensors}
        if f'blk.{layer}.ffn_gate_exps.weight' in td:
            found = (gg, td); break
    assert found, layer
    gg, td = found
    bundle = {'layer': layer}
    for kind, ggname, shape in [
        ('gate', f'blk.{layer}.ffn_gate_exps.weight', (256,512,2048)),
        ('up',   f'blk.{layer}.ffn_up_exps.weight',   (256,512,2048)),
        ('down', f'blk.{layer}.ffn_down_exps.weight', (256,2048,512)),
    ]:
        t = td[ggname]
        if kind in ('gate','up'):
            arr = np.array(t.data).reshape(256,512,4096).view(np.uint16).reshape(256,512,2048)
        else:
            arr = np.array(t.data).reshape(256,2048,1024).view(np.uint16).reshape(256,2048,512)
        bundle[kind] = torch.from_numpy(arr.copy()).view(torch.bfloat16)
        print(layer, kind, bundle[kind].shape, flush=True)
    # router f32 [256,2048] rows-experts
    tr = td[f'blk.{layer}.ffn_gate_inp.weight']
    bundle['router'] = torch.from_numpy(np.array(tr.data).reshape(256,2048).astype(np.float32).copy())
    path = f'{OUT}/layer{layer}_experts.pt'
    torch.save(bundle, path)
    h = hashlib.sha256(open(path,'rb').read()).hexdigest()
    man['layers'][str(layer)] = {'path': path, 'sha256': h, 'gguf': gg}
    print('saved', path, h[:16], flush=True)
json.dump(man, open(f'{OUT}/EXTRACT_MANIFEST.json','w'), indent=1)
print('DONE')
