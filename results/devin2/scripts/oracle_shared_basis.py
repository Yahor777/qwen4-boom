"""shared nonlinear bank oracle — CPU-only, existing aligned data.
F_e(x) = D[c_e ⊙ SiLU(Ux) ⊙ Vx]; shared U,V,D across experts, per-expert fixed coefficients c_e.
Phase A: decisive structural pre-tests (cross-expert hidden correlation, CP diagnostics, EY tails).
Phase B: small train-only fit, heldout eval, vs linear Eckart-Young baseline."""
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import rollout_lib as RL
torch.set_num_threads(28)
t0 = time.time()

L = 0
data, docs = RL.load_all()
d0 = data[L]
X = d0['X']  # [N, 2048] fp32 cpu
Ids = d0['I']  # [N, 8]
splits = d0['split']
b = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
Wg, Wu, Wd = b['gate'].float(), b['up'].float(), b['down'].float()  # [256,512,2048],[256,512,2048],[256,2048,512]

# choose top-frequency experts from TRAIN rows only (no val leakage)
tr_mask = torch.nonzero(torch.from_numpy(splits=='train')).squeeze(1)
va_mask = torch.nonzero(torch.from_numpy(splits=='val')).squeeze(1)
cnt = torch.zeros(256)
Idtr = Ids[tr_mask]
for e in range(256): cnt[e] = (Idtr==e).sum()
top = torch.topk(cnt, 24).indices.tolist()
print('top24 experts:', top[:8], '...', flush=True)

# collect rows per expert (train/heldout disjoint), up to 400 train / 128 heldout each
def rows_for(e, mask, nmax):
    sel = torch.nonzero((Ids[mask]==e).any(1)).squeeze(1)
    idx = mask[sel]
    return idx[:nmax]
per = {}
for e in top:
    tri = rows_for(e, tr_mask, 400)
    vai = rows_for(e, va_mask, 128)
    if len(tri) >= 100 and len(vai) >= 64:
        per[e] = (tri, vai)
print(f'experts with enough rows: {len(per)}', flush=True)
if len(per) < 8:
    print('BLOCKED: fewer than 8 experts with aligned rows >=100train/64val', flush=True)
    json.dump({'status':'BLOCKED','missing':f'only {len(per)} experts with aligned rows'}, open('oracle_shared_basis_result.json','w'))
    sys.exit(0)

# compute exact hidden activations and outputs
def hidden(x, e):
    return torch.nn.functional.silu(x @ Wg[e].T) * (x @ Wu[e].T)  # [n,512]
Htr, Hva, Ytr, Yva, Xtr_d, Xva_d = {}, {}, {}, {}, {}, {}
for e,(tri,vai) in per.items():
    xt = X[tri]; xv = X[vai]
    ht = hidden(xt, e); hv = hidden(xv, e)
    Htr[e], Hva[e] = ht, hv
    Ytr[e], Yva[e] = ht @ Wd[e].T, hv @ Wd[e].T
    Xtr_d[e], Xva_d[e] = xt, xv
print('expert data computed', time.time()-t0, flush=True)

# PHASE A1: cross-expert hidden correlation at same rows (use experts pair overlap rows approximated by same input rows)
# simpler: correlation between hidden vectors of different experts on SAME inputs
es = list(per.keys())
e0, e1 = es[0], es[1]
common = rows_for(e0, tr_mask, 200)
xt = X[common]
h_a = hidden(xt, e0); h_b = hidden(xt, e1)
ha_n = h_a / h_a.norm(dim=1, keepdim=True).clamp_min(1e-9)
hb_n = h_b / h_b.norm(dim=1, keepdim=True).clamp_min(1e-9)
cos_ab = (ha_n * hb_n).sum(1)
print(f'PHASE A1 cross-expert hidden cos same-x L{e0}vL{e1}: mean {cos_ab.mean():.4f} p90 {cos_ab.abs().quantile(0.9):.4f}', flush=True)

# PHASE A2: Eckart-Young tails — SVD of stacked hidden activations (linear shared subspace evidence)
Hstack = torch.cat([Htr[e] for e in es[:12]], 0)  # [n*12, 512]
Hc = Hstack - Hstack.mean(0)
sv = torch.linalg.svdvals(Hc)
energy = (sv**2)
cum = energy.cumsum(0) / energy.sum()
tails = {}
for r in [8, 16, 32, 64, 128, 256]:
    tails[str(r)] = float(1 - cum[min(r,511)])
print('PHASE A2 hidden-activation EY tail error vs rank:', {k: round(v,4) for k,v in tails.items()}, flush=True)

# also output-space SVD tails
Ystack = torch.cat([Ytr[e] for e in es[:12]], 0)
Yc = Ystack - Ystack.mean(0)
svy = torch.linalg.svdvals(Yc)
cumy = (svy**2).cumsum(0) / (svy**2).sum()
tailsy = {str(r): float(1 - cumy[min(r,2047 if r<2048 else 2047)]) for r in [8,16,32,64,128,256] if r < len(cumy)+1}
print('output-space EY tails:', {k: round(v,4) for k,v in tailsy.items()}, flush=True)

# PHASE A3: CP-diagnostic — if h_e(x) = c_e ⊙ b(x), then for fixed dimension d, h_e(x)_d / h_e'(x)_d constant across x.
# test ratio variance for a few dims across expert pairs
dims = [0, 100, 300]
cp = {}
for d in dims:
    ra = h_a[:, d] / h_b[:, d].clamp_min(1e-6) * torch.sign(h_b[:, d]).clamp(min=-1,max=1)
    # safer: correlation of |h_a[:,d]| vs |h_b[:,d]| — CP implies proportional magnitudes
    ca = torch.corrcoef(torch.stack([h_a[:, d].abs(), h_b[:, d].abs()]))[0,1]
    cp[str(d)] = float(ca)
print('PHASE A3 CP |h| correlation across experts per dim:', cp, flush=True)

json.dump(dict(phase='A', cross_expert_hidden_cos=float(cos_ab.mean()), ey_hidden_tails=tails, ey_output_tails=tailsy, cp_corr=cp,
               experts_used=len(per), note='pre-fit structural diagnostics'),
          open('oracle_phaseA.json','w'), indent=1)
print('PHASE-A-DONE', time.time()-t0, flush=True)
