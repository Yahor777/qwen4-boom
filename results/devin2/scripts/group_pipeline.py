# Groupwise sensitivity pipeline: extract group -> requant -> f16 effective -> gguf rewrite
import sys, numpy as np, gguf, os

SRC = '/home/ubuntu/work/devin2/active_candidate/hybrid_joined.gguf'
WORK = '/home/ubuntu/work/devin2/groupsense'
os.makedirs(WORK, exist_ok=True)

def group_tensors(pattern):
    r = gguf.GGUFReader(SRC)
    import re
    return [t for t in r.tensors if re.match(pattern.replace('*', r'\d+'), t.name)]

def extract_group(pattern, tag):
    """dequantize group tensors to fp32 files, one per unique shape-class"""
    ts = group_tensors(pattern)
    print('group', tag, 'ntensors', len(ts), flush=True)
    meta = []
    for t in ts:
        arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        fp = f'{WORK}/{tag}__{t.name.replace(".","_")}.f32'
        arr.tofile(fp)
        meta.append({'name': t.name, 'file': fp, 'shape': [int(x) for x in t.shape], 'type': str(t.tensor_type).split('.')[-1].split(' ')[0]})
    import json
    json.dump(meta, open(f'{WORK}/{tag}_meta.json','w'))
    print('extracted', tag, flush=True)

if __name__ == '__main__':
    extract_group(sys.argv[1], sys.argv[2])
