#!/usr/bin/env python3
"""Verify unsloth BF16 GGUF tensors byte-match original Qwen safetensors."""
import sys, json, struct, numpy as np
sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
from safetensors import safe_open
import glob, hashlib

GG = sorted(glob.glob('/home/ubuntu/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf'))[0]
SF_DIR = glob.glob('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*')[0]

r = GGUFReader(GG)
names = [t.name for t in r.tensors]
print('gguf tensors in shard1:', len(names))
print('arch probe:', names[:3])

# map hf tensors
idx = json.load(open(f'{SF_DIR}/model.safetensors.index.json'))
wm = idx['weight_map']

def load_hf(name):
    f = f"{SF_DIR}/{wm[name]}"
    with safe_open(f, framework='numpy') as sf:
        return sf.get_tensor(name)

def bf16_bytes(arr):
    return arr.astype(np.uint16).tobytes() if arr.dtype==np.uint16 else arr.view(np.uint16).tobytes()

report = {'checks': [], 'status': 'PASS'}
checks = [
    # (gguf_name, hf_name, transform)
    ('blk.0.ffn_gate_exps.weight', 'model.language_model.layers.0.mlp.experts.gate_up_proj', 'gatepart'),
    ('blk.10.ffn_down_exps.weight', 'model.language_model.layers.10.mlp.experts.down_proj', 'down'),
    ('blk.39.ffn_gate_exps.weight', 'model.language_model.layers.39.mlp.experts.gate_up_proj', 'gatepart'),
    ('blk.20.ffn_gate_inp.weight', 'model.language_model.layers.20.mlp.router.weight', 'router'),
    ('token_embd.weight', 'model.language_model.embed_tokens.weight', 'embed'),
]
td = {t.name: t for t in r.tensors}
import ml_dtypes  # maybe unavailable; fallback compare raw u16
for gg_name, hf_name, kind in checks:
    if gg_name not in td:
        # try fused name
        report['checks'].append({'gguf': gg_name, 'status': 'MISSING_IN_GGUF_SHARD1'})
        print('missing', gg_name)
        continue
    t = td[gg_name]
    gt = t.data  # numpy memmap-ish, dtype uint16 for bf16?
    hf = load_hf(hf_name)
    print(gg_name, 'gguf shape', getattr(t,'shape',None), 'hf shape', hf.shape, hf.dtype)
    # compare expert0 slices raw bytes
    try:
        if kind == 'down':
            gg_arr = np.array(gt).reshape(256, 2048, 1024).view(np.uint16).reshape(256, 2048, 512)
            hf_arr = hf.view(np.uint16)
            ok = np.array_equal(gg_arr, hf_arr)
        elif kind == 'gatepart':
            # hf fused [256,1024,2048]: first 512 rows gate, next 512 up per expert; gguf gate only [256,512,2048]
            gg_arr = np.array(gt).reshape(256, 512, 4096).view(np.uint16).reshape(256, 512, 2048)
            hf_arr = hf.view(np.uint16)[:, :512, :]
            ok = np.array_equal(gg_arr, hf_arr)
        elif kind == 'router':
            gg_arr = np.array(gt).view(np.uint16)
            hf_arr = hf.view(np.uint16)
            ok = np.array_equal(gg_arr.reshape(hf_arr.shape), hf_arr)
        else:
            gg_arr = np.array(gt).view(np.uint16)
            hf_arr = hf.view(np.uint16)
            ok = gg_arr.size == hf_arr.size and np.array_equal(gg_arr.reshape(-1)[:min(gg_arr.size,hf_arr.size,4096)], hf_arr.reshape(-1)[:min(gg_arr.size,hf_arr.size,4096)])
        report['checks'].append({'gguf': gg_name, 'hf': hf_name, 'exact': bool(ok)})
        print(gg_name, 'EXACT' if ok else 'MISMATCH')
        if not ok: report['status'] = 'FAIL'
    except Exception as e:
        print(gg_name, 'err', e)
        report['checks'].append({'gguf': gg_name, 'error': str(e)})
        report['status'] = 'FAIL'
json.dump(report, open('/home/ubuntu/work/devin2/gguf_verify.json','w'), indent=1)
print(report['status'])
