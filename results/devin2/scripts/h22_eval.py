# H22 eval: whole-tensor production-faithful imatrix variants vs production dequant reference
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture_student'
from pilot_build_errors import load_layer_rows
torch.set_num_threads(16)
dev = 'cuda'
layer = 10
X, I, Lg, Dd, docs = load_layer_rows(layer)
tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
split_of = {i: tm[d]['split'] for i, d in enumerate(docs)}
sarr = np.array([split_of[i] for i in Dd], dtype=object)
Xt = torch.from_numpy(X).float().to(dev)
It = torch.from_numpy(I.astype(np.int64)).to(dev)
probs = torch.softmax(torch.from_numpy(Lg).float().to(dev), dim=1)
w8 = torch.gather(probs, 1, It); w8 = w8 / w8.sum(1, keepdim=True)
b = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{layer}_experts.pt', map_location='cpu', weights_only=False)
WgT, WuT, WdT = b['gate'].float().to(dev), b['up'].float().to(dev), b['down'].float().to(dev)
OUT = f'/home/ubuntu/work/devin2/pilot/l{layer}/h22'
shapes = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}
va = torch.nonzero(torch.from_numpy(sarr == 'val').to(dev)).squeeze(1)

def load_whole(tag):
    W = {}
    for kind,(nr,nc) in shapes.items():
        a = np.fromfile(f'{OUT}/{kind}_{tag}.dequant.f32', dtype=np.float32).reshape(256, nr, nc)
        W[kind] = torch.from_numpy(a).float().to(dev)
    return W

def teacher(rows):
    Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
    n = len(rows)
    o = torch.zeros(n, 2048, device=dev)
    for e in torch.unique(ids).tolist():
        mask = (ids == e)
        rr, ss = torch.nonzero(mask, as_tuple=True)
        if len(rr) == 0: continue
        xsub = Xe[rr]
        g = xsub @ WgT[e].T; u = xsub @ WuT[e].T
        h = torch.nn.functional.silu(g)*u
        o[rr] += w[rr, ss].unsqueeze(1) * (h @ WdT[e].T)
    return o

def mixture_rows(W, rows):
    Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
    n = len(rows)
    o = torch.zeros(n, 2048, device=dev)
    for e in torch.unique(ids).tolist():
        mask = (ids == e)
        rr, ss = torch.nonzero(mask, as_tuple=True)
        if len(rr) == 0: continue
        xsub = Xe[rr]
        g = xsub @ W['gate'][e].T; u = xsub @ W['up'][e].T
        h = torch.nn.functional.silu(g)*u
        o[rr] += w[rr, ss].unsqueeze(1) * (h @ W['down'][e].T)
    return o

def evalW(W):
    errs = []
    with torch.no_grad():
        for j0 in range(0, len(va), 1024):
            rows = va[j0:j0+1024]
            t = teacher(rows)
            s = mixture_rows(W, rows)
            errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
    return torch.cat(errs).mean().item()

res = {}
for tag in ['matched','english','none']:
    try:
        W = load_whole(tag)
        res[f'{tag}_val'] = evalW(W)
        print(f'{tag}: {res[f"{tag}_val"]:.4f}', flush=True)
        del W; torch.cuda.empty_cache()
    except Exception as ex:
        print(tag, 'unavailable', ex, flush=True)
res['production_udq3xl_val'] = 0.1303
res['note'] = 'whole-tensor production-faithful quantization, tensor-level imatrix from train corpus; student-state eval same rows as all prior'
json.dump(res, open('/home/ubuntu/work/devin2/h22_eval.json','w'), indent=1)
print('DONE')
