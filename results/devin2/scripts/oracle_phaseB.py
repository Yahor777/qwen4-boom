"""phase B: small train-only CP-form fit F_e(x)=D[c_e⊙SiLU(Ux)⊙Vx], heldout eval. CPU-only bounded."""
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import rollout_lib as RL
torch.set_num_threads(28)
t0 = time.time()

L = 0
data, docs = RL.load_all()
d0 = data[L]
X = d0['X']; Ids = d0['I']; splits = d0['split']
b = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
Wg, Wu, Wd = b['gate'].float(), b['up'].float(), b['down'].float()

tr_mask = torch.nonzero(torch.from_numpy(splits=='train')).squeeze(1)
va_mask = torch.nonzero(torch.from_numpy(splits=='val')).squeeze(1)
cnt = torch.zeros(256)
Idtr = Ids[tr_mask]
for e in range(256): cnt[e] = (Idtr==e).sum()
top = torch.topk(cnt, 24).indices.tolist()

def rows_for(e, mask, nmax):
    sel = torch.nonzero((Ids[mask]==e).any(1)).squeeze(1)
    return mask[sel][:nmax]

per = {}
for e in top[:8]:
    tri = rows_for(e, tr_mask, 150)
    vai = rows_for(e, va_mask, 64)
    if len(tri) >= 100 and len(vai) >= 48:
        per[e] = (tri, vai)
es = list(per.keys())
print(f'fit experts: {len(es)}', flush=True)

def hidden(x, e):
    return torch.nn.functional.silu(x @ Wg[e].T) * (x @ Wu[e].T)

# assemble tensors: align per expert
Xtr = torch.cat([X[per[e][0]] for e in es], 0)
Ytr = torch.cat([hidden(X[per[e][0]], e) @ Wd[e].T for e in es], 0)
Etr = torch.cat([torch.full((len(per[e][0]),), i, dtype=torch.long) for i,e in enumerate(es)], 0)
Xva = torch.cat([X[per[e][1]] for e in es], 0)
Yva = torch.cat([hidden(X[per[e][1]], e) @ Wd[e].T for e in es], 0)
Eva = torch.cat([torch.full((len(per[e][1]),), i, dtype=torch.long) for i,e in enumerate(es)], 0)
print('train rows', len(Xtr), 'heldout rows', len(Xva), flush=True)

def evaluate(tag):
    res = {}
    with torch.no_grad():
        tot_rel = 0; n = 0
        for i in range(len(es)):
            m = Eva==i
            xv, yv = Xva[m], Yva[m]
            bx = torch.nn.functional.silu(xv @ U) * (xv @ Vm)
            pred = (C[i] * bx) @ Dm
            rel = ((pred - yv)**2).sum(1).mean() / (yv**2).sum(1).mean()
            # baselines: zero (1.0 by construction), per-expert train-mean predictor
            ym = torch.cat([Ytr[Etr==i]],0).mean(0)
            relmean = ((ym - yv)**2).sum(1).mean() / (yv**2).sum(1).mean()
            res[str(es[i])] = dict(cp_rel=float(rel), mean_baseline=float(relmean))
            tot_rel += float(rel); n += 1
    print(f'{tag}: mean heldout relL2sq {tot_rel/n:.4f}', res, flush=True)
    return res, tot_rel/n

r = 64
torch.manual_seed(0)
H = 2048
U = torch.randn(H, r) * (H**-0.5); U.requires_grad_(True)
Vm = torch.randn(H, r) * (H**-0.5); Vm.requires_grad_(True)
Dm = torch.randn(r, H) * (r**-0.5); Dm.requires_grad_(True)
C = torch.randn(len(es), r) * 0.1; C.requires_grad_(True)
opt = torch.optim.Adam([U, Vm, Dm, C], lr=3e-3)
nsteps = 1200
for step in range(nsteps):
    bx = torch.nn.functional.silu(Xtr @ U) * (Xtr @ Vm)
    pred = (C[Etr] * bx) @ Dm
    loss = ((pred - Ytr)**2).sum(1).mean() / (Ytr**2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 300 == 0:
        print(f'step {step} train relL2sq {loss.item():.4f} t{time.time()-t0:.0f}', flush=True)
res, meanrel = evaluate('final r64')
# linear Eckart-Young-matched baseline: rank-64 shared linear basis with per-expert coefficients
# F_lin(x) = Dl[cl_e ⊙ (Ul x)] — same form without nonlinearity
torch.manual_seed(0)
Ul = torch.randn(H, r) * (H**-0.5); Ul.requires_grad_(True)
Dl = torch.randn(r, H) * (r**-0.5); Dl.requires_grad_(True)
Cl = torch.randn(len(es), r) * 0.1; Cl.requires_grad_(True)
opt2 = torch.optim.Adam([Ul, Dl, Cl], lr=3e-3)
for step in range(nsteps):
    pred = (Cl[Etr] * (Xtr @ Ul)) @ Dl
    loss = ((pred - Ytr)**2).sum(1).mean() / (Ytr**2).sum(1).mean()
    opt2.zero_grad(); loss.backward(); opt2.step()
linres = {}
with torch.no_grad():
    tot = 0
    for i in range(len(es)):
        m = Eva==i
        xv, yv = Xva[m], Yva[m]
        pred = (Cl[i] * (xv @ Ul)) @ Dl
        rel = ((pred - yv)**2).sum(1).mean() / (yv**2).sum(1).mean()
        linres[str(es[i])] = float(rel); tot += float(rel)
print(f'linear rank64 baseline mean heldout relL2sq {tot/len(es):.4f}', linres, flush=True)
out = dict(r=r, experts=len(es), train_rows=len(Xtr), heldout_rows=len(Xva),
           cp_form=res, cp_mean=meanrel, linear_mean=tot/len(es), linear_per=linres,
           walltime=time.time()-t0)
json.dump(out, open('oracle_phaseB_result.json','w'), indent=1)
print('PHASE-B-DONE', flush=True)
