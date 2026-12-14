# H21 eval: mixture error val + rare tails for calibration variants vs production/plain references
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture_student'
from pilot_build_errors import load_layer_rows
torch.set_num_threads(16)
dev = 'cuda'
layer = 10
t0 = time.time()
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
OUT = f'/home/ubuntu/work/devin2/pilot/l{layer}/h21'
shapes = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}
va = torch.nonzero(torch.from_numpy(sarr == 'val').to(dev)).squeeze(1)

def load_variant(tag):
    W = {'gate': torch.zeros(256,512,2048), 'up': torch.zeros(256,512,2048), 'down': torch.zeros(256,2048,512)}
    for kind,(nr,nc) in shapes.items():
        for e in range(256):
            a = np.fromfile(f'{OUT}/dq{tag}_{e}_{kind}.f32', dtype=np.float32).reshape(nr,nc)
            W[kind][e] = torch.from_numpy(a)
    return {k: v.to(dev) for k,v in W.items()}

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

res = {}
per_row = {}
for tag in ['B','C']:
    W = load_variant(tag)
    errs = []
    with torch.no_grad():
        for j0 in range(0, len(va), 1024):
            rows = va[j0:j0+1024]
            t = teacher(rows)
            s = mixture_rows(W, rows)
            errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
    e = torch.cat(errs)
    res[f'{tag}_val'] = e.mean().item()
    per_row[tag] = e
    print(f'{tag}: val {res[f"{tag}_val"]:.4f}', flush=True)
    del W
    torch.cuda.empty_cache()

# references: production udq3 and plain q3/q4 from earlier runs on same student captures
ud = torch.load('/home/ubuntu/work/devin2/pilot/layer10_experts_udq3.pt', map_location='cpu', weights_only=False)
WU = {k: ud[k].float().permute(2,1,0).contiguous().to(dev) for k in ['gate','up','down']}
errs = []
with torch.no_grad():
    for j0 in range(0, len(va), 1024):
        rows = va[j0:j0+1024]
        t = teacher(rows)
        s = mixture_rows(WU, rows)
        errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
e = torch.cat(errs)
res['production_udq3xl_val'] = e.mean().item()
per_row['prod'] = e
print('production:', round(res['production_udq3xl_val'],4), flush=True)

# rare tails: cold-expert exposure split
wfreqslot = torch.zeros(256, device=dev)
for eid in range(256): wfreqslot[eid] = (It == eid).sum()
order = torch.argsort(-wfreqslot)
hotmask = torch.zeros(256, dtype=torch.bool, device=dev); hotmask[order[:128]] = True
slot_hot = hotmask[It]
cw = torch.where(slot_hot, torch.zeros_like(w8), w8).sum(1)
q90 = torch.quantile(cw[va], 0.9)
tail_rows = va[cw[va] > q90]
main_rows = va[cw[va] <= q90]
res['tails'] = {}
idx_in_va = {int(r): i for i, r in enumerate(va.tolist())}
for tag in ['B','C','prod']:
    ti = torch.tensor([idx_in_va[int(r)] for r in tail_rows], device=dev)
    mi = torch.tensor([idx_in_va[int(r)] for r in main_rows], device=dev)
    res['tails'][tag] = dict(tail=float(per_row[tag][ti].mean()), main=float(per_row[tag][mi].mean()))
print('tails', json.dumps(res['tails'], indent=1))
res['references'] = {'plain_q3': 0.1985, 'plain_q4': 0.0938, 'note': 'plain refs from exact uniform caches same student states'}
json.dump(res, open('/home/ubuntu/work/devin2/h21_eval.json','w'), indent=1)
print('DONE', round(time.time()-t0))
