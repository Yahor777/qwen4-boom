import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = "/home/ubuntu/work/devin2/capture_student"
from pilot_build_errors import load_layer_rows
torch.set_num_threads(24)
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
ud = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{L}_experts_udq3.pt', map_location='cpu', weights_only=False)
WgQ = ud['gate'].float().permute(2,1,0).contiguous().to(dev)
WuQ = ud['up'].float().permute(2,1,0).contiguous().to(dev)
WdQ = ud['down'].float().permute(2,1,0).contiguous().to(dev)
print('loaded', f'{time.time()-t0:.0f}s', flush=True)

def mixture_rows(Wg, Wu, Wd, rows, A=None, Bm=None):
    Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
    n = len(rows)
    out = torch.zeros(n, 2048, device=dev)
    for e in torch.unique(ids).tolist():
        mask = (ids == e)
        rr, ss = torch.nonzero(mask, as_tuple=True)
        if len(rr) == 0: continue
        xsub = Xe[rr]
        g = xsub @ Wg[e].T; u = xsub @ Wu[e].T
        h = torch.nn.functional.silu(g) * u
        o = h @ Wd[e].T
        if A is not None:
            o = o + (h @ Bm[e].T) @ A[e].T
        out[rr] += w[rr, ss].unsqueeze(1) * o
    return out

va = torch.nonzero(torch.from_numpy(row_split == 'val').to(dev)).squeeze(1)
tr = torch.nonzero(torch.from_numpy(row_split == 'train').to(dev)).squeeze(1)

def eval_err(A=None, Bm=None, use_teacher=False, idx=None):
    idx = va if idx is None else idx
    errs = []
    with torch.no_grad():
        for j0 in range(0, len(idx), 1024):
            rows = idx[j0:j0+1024]
            t = mixture_rows(WgT, WuT, WdT, rows)
            s = mixture_rows(WgT if use_teacher else WgQ, WuT if use_teacher else WuQ, WdT if use_teacher else WdQ, rows, A, Bm)
            errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
    return torch.cat(errs).mean().item()

res = {}
res['q3_frozen_val'] = eval_err()
print('q3 frozen baseline val:', round(res['q3_frozen_val'],4), f'{time.time()-t0:.0f}s', flush=True)

# train low-rank correction r16
r = 16
torch.manual_seed(0)
A = (torch.randn(256, 2048, r, device=dev) * 0.0).requires_grad_(True)  # zero-init A so start = frozen exactly
Bm = torch.randn(256, r, 512, device=dev) * 0.02
Bm = Bm.requires_grad_(True)
opt = torch.optim.Adam([A, Bm], lr=3e-3)
trsel = tr[torch.randperm(len(tr))[:12000]]
for epoch in range(30):
    perm = trsel[torch.randperm(len(trsel))]
    tot = 0; nb = 0
    for j0 in range(0, len(perm), 1024):
        rows = perm[j0:j0+1024]
        with torch.no_grad():
            t = mixture_rows(WgT, WuT, WdT, rows)
        s = mixture_rows(WgQ, WuQ, WdQ, rows, A, Bm)
        loss = ((s - t)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item(); nb += 1
    if epoch % 10 == 9 or epoch == 0:
        print(f'ep{epoch} loss {tot/nb:.6f} {time.time()-t0:.0f}s', flush=True)
res['lowrank_r16_trained_val'] = eval_err(A.detach(), Bm.detach())
print('lowrank r16 trained STUDENT-STATE val:', round(res['lowrank_r16_trained_val'],4), flush=True)
res['lowrank_r16_bytes_per_expert_fp16'] = r*(2048+512)*2
res['lowrank_r16_overhead_pct'] = r*(2048+512)*2 / 1351680 * 100

# random-init control same bytes (untrained)
torch.manual_seed(1)
Ac = torch.randn(256, 2048, r, device=dev) * 0.005
Bc = torch.randn(256, r, 512, device=dev) * 0.02
res['lowrank_random_init_val'] = eval_err(Ac, Bc)
print('lowrank random-init control val:', round(res['lowrank_random_init_val'],4), flush=True)

# sanity: zero-init start should equal frozen
res['zero_init_check_val'] = eval_err(torch.zeros(256,2048,r,device=dev), Bm.detach())
res['input_states'] = 'TEACHER bf16 captured states — STUDENT capture in progress, rerun planned; isolates correction capacity from state-distribution shift'
res['loss'] = 'mixture MSE vs bf16 teacher mixture on same input rows; train docs only for fitting, val for eval'
res['verdict_preview'] = 'positive only if trained val << frozen AND << random-init control'
json.dump(res, open('/home/ubuntu/work/devin2/recovery_student.json','w'), indent=1)
torch.save({'A': A.detach().cpu(), 'B': Bm.detach().cpu()}, '/home/ubuntu/work/devin2/pilot/l10_lowrank_r16_student.pt')
print('DONE', f'{time.time()-t0:.0f}s')
