# frequency-weighted mixed-precision allocation, L10, student states, exact byte ledger
# hot experts high precision / cold low precision at EQUAL total bytes vs uniform q3
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture_student'
from pilot_build_errors import load_layer_rows
torch.set_num_threads(16)
dev = 'cuda'
t0 = time.time()
L = 10
X, I, Lg, D, docs = load_layer_rows(L)
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}
row_split = np.array([splitmap.get(docs[di],'?') for di in D])
Xt = torch.from_numpy(X).float().to(dev)
It = torch.from_numpy(I).long().to(dev)
lg = torch.from_numpy(Lg).float().to(dev)
probs = torch.softmax(lg, 1)
w8 = torch.gather(probs, 1, It); w8 = w8 / w8.sum(1, keepdim=True)
b16 = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{L}_experts.pt', map_location='cpu', weights_only=False)
WgT, WuT, WdT = b16['gate'].float().to(dev), b16['up'].float().to(dev), b16['down'].float().to(dev)

# load exact dequantized caches per recipe [out,in,expert] ordering? check shapes
def load_deq(kind, recipe):
    a = np.fromfile(f'/home/ubuntu/work/devin2/pilot/l10/{kind}_{recipe}.dequant.f32', dtype=np.float32)
    shapes = {'gate': (256,512,2048), 'up': (256,512,2048), 'down': (256,2048,512)}
    sh = shapes[kind]
    a = torch.from_numpy(a.reshape(sh))
    return a
meta = json.load(open('/home/ubuntu/work/devin2/pilot/l10/errorcache_meta.json'))
print('meta keys', list(meta.keys())[:6] if isinstance(meta, dict) else meta[:2])
recipes = {}
for rec in ['q2_K','q3_K','q4_K']:
    recipes[rec] = dict(
        gate=load_deq('gate',rec).float().to(dev),
        up=load_deq('up',rec).float().to(dev),
        down=load_deq('down',rec).float().to(dev))
print('dequants loaded', f'{time.time()-t0:.0f}s', flush=True)
# exact packed bytes per expert per recipe from packed files
import os
def packed_bytes(kind, rec):
    return os.path.getsize(f'/home/ubuntu/work/devin2/pilot/l10/{kind}_{rec}.packed')/256.0
pb = {rec: sum(packed_bytes(k,rec) for k in ['gate','up','down']) for rec in recipes}
print('packed bytes/expert:', {k: round(v) for k,v in pb.items()})

# verify layout consistency: mixture of uniform q3 should reproduce ~0.132 val error
def mixture_rows(sel, rows):
    # sel: per-expert recipe assignment array [256] of recipe names
    Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
    n = len(rows)
    out = torch.zeros(n, 2048, device=dev)
    for e in torch.unique(ids).tolist():
        mask = (ids == e)
        rr, ss = torch.nonzero(mask, as_tuple=True)
        if len(rr) == 0: continue
        rec = sel[e]
        Wg, Wu, Wd = recipes[rec]['gate'][e], recipes[rec]['up'][e], recipes[rec]['down'][e]
        xsub = Xe[rr]
        g = xsub @ Wg.T; u = xsub @ Wu.T
        h = torch.nn.functional.silu(g) * u
        o = h @ Wd.T
        out[rr] += w[rr, ss].unsqueeze(1) * o
    return out

def teacher_rows(rows):
    Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
    n = len(rows)
    out = torch.zeros(n, 2048, device=dev)
    for e in torch.unique(ids).tolist():
        mask = (ids == e)
        rr, ss = torch.nonzero(mask, as_tuple=True)
        if len(rr) == 0: continue
        xsub = Xe[rr]
        g = xsub @ WgT[e].T; u = xsub @ WuT[e].T
        h = torch.nn.functional.silu(g) * u
        out[rr] += w[rr, ss].unsqueeze(1) * (h @ WdT[e].T)
    return out

va = torch.nonzero(torch.from_numpy(row_split == 'val').to(dev)).squeeze(1)
def eval_sel(sel, idx=None):
    idx = va if idx is None else idx
    errs = []
    with torch.no_grad():
        for j0 in range(0, len(idx), 1024):
            rows = idx[j0:j0+1024]
            t = teacher_rows(rows)
            s = mixture_rows(sel, rows)
            errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
    return torch.cat(errs).mean().item()

res = {'packed_bytes_per_expert': pb, 'input_states': 'student UD-Q3 captured'}
for rec in ['q2_K','q3_K','q4_K']:
    sel = [rec]*256
    res[f'uniform_{rec}_val'] = eval_sel(sel)
    print(f'uniform {rec}: {res[f"uniform_{rec}_val"]:.4f} bytes {pb[rec]:.0f}', flush=True)

# frequency-weighted mixed allocations at EQUAL bytes to uniform q3
wfreq = torch.load('/home/ubuntu/work/devin2/pilot/l10_expert_freq.pt', weights_only=False)['wfreq']
order = torch.argsort(-wfreq)  # hottest first
target = pb['q3_K'] * 256  # total byte budget
for frac_hot in [0.25, 0.5]:
    nhot = int(256*frac_hot)
    # hot q4, cold q2: cost check
    best = None
    sel = np.array(['q2_K']*256, dtype=object)
    hot = order[:nhot].tolist()
    for e in hot: sel[e] = 'q4_K'
    total = sum(pb[sel[e]] for e in range(256))
    # adjust: if over budget, move coldest hot experts to q3/q2 — greedy equalization: use q3 for marginal
    res[f'mixed_hot{frac_hot}_q4q2_bytes_ratio'] = total/target
    res[f'mixed_hot{frac_hot}_q4q2_val'] = eval_sel(list(sel))
    print(f'mixed hot{frac_hot} q4/q2: val {res[f"mixed_hot{frac_hot}_q4q2_val"]:.4f} bytes ratio {total/target:.3f}', flush=True)
    # equalized version: hot q3.5~ mix q4/q3, cold q2 to hit budget — approximate: hot q3, coldest half q2
    sel2 = np.array(['q3_K']*256, dtype=object)
    ncold = int(256*(1-frac_hot))
    cold = order[-ncold:].tolist()
    for e in cold: sel2[e] = 'q2_K'
    upgrade = order[:nhot].tolist()
    for e in upgrade: sel2[e] = 'q4_K'
    total2 = sum(pb[sel2[e]] for e in range(256))
    res[f'mixed2_hot{frac_hot}_bytes_ratio'] = total2/target
    res[f'mixed2_hot{frac_hot}_val'] = eval_sel(list(sel2))
    print(f'mixed2 hot{frac_hot}: val {res[f"mixed2_hot{frac_hot}_val"]:.4f} bytes ratio {total2/target:.3f}', flush=True)

json.dump(res, open('/home/ubuntu/work/devin2/mixedprec_l10.json','w'), indent=1)
print('DONE', f'{time.time()-t0:.0f}s')
