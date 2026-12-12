# H20 consolidated: exact packed + frequency-weighted ACTIVE bytes, multi-layer allocations
# layers 0/10/20/39, hot25/hot50, frequency vs sensitivity-weighted, rare tails, exact byte ledger
import torch, numpy as np, json, sys, time, os
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
from pilot_build_errors import load_layer_rows
torch.set_num_threads(16)
dev = 'cuda'
t0 = time.time()
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}
shapes = {'gate': (256,512,2048), 'up': (256,512,2048), 'down': (256,2048,512)}
out = {'layers': {}, 'method': 'exact ggml dequant caches, student-state inputs where available else teacher (L0/20/39 have no student capture — documented)', 'active_bytes_definition': 'per token = sum over 8 routed slots of full packed expert bytes read; expectation over real routing distribution, NOT mixture-weight weighted'}

for L in [0, 10, 20, 39]:
    # student capture only exists for 9 docs and L10 primary — use teacher captures for full coverage, documented
    pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture'
    X, I, Lg, D, docs = load_layer_rows(L)
    row_split = np.array([splitmap.get(docs[di],'?') for di in D])
    Xt = torch.from_numpy(X).float().to(dev)
    It = torch.from_numpy(I).long().to(dev)
    lg = torch.from_numpy(Lg).float().to(dev)
    probs = torch.softmax(lg, 1)
    w8 = torch.gather(probs, 1, It); w8 = w8 / w8.sum(1, keepdim=True)
    b16 = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{L}_experts.pt', map_location='cpu', weights_only=False)
    WgT, WuT, WdT = b16['gate'].float().to(dev), b16['up'].float().to(dev), b16['down'].float().to(dev)
    def load_deq(kind, recipe):
        a = np.fromfile(f'/home/ubuntu/work/devin2/pilot/l{L}/{kind}_{recipe}.dequant.f32', dtype=np.float32)
        return torch.from_numpy(a.reshape(shapes[kind])).float().to(dev)
    recipes = {rec: dict(gate=load_deq('gate',rec), up=load_deq('up',rec), down=load_deq('down',rec)) for rec in ['q2_K','q3_K','q4_K']}
    pb = {rec: sum(os.path.getsize(f'/home/ubuntu/work/devin2/pilot/l{L}/{k}_{rec}.packed')/256.0 for k in ['gate','up','down']) for rec in recipes}
    # slot frequency (count of appearances in top8 across all rows)
    freq = torch.zeros(256, device=dev)
    for e in range(256):
        freq[e] = (It == e).sum().item()
    order = torch.argsort(-freq)
    va = torch.nonzero(torch.from_numpy(row_split == 'val').to(dev)).squeeze(1)

    def rows_out(sel, rows):
        Xe = Xt[rows]; ids = It[rows]; w = w8[rows]
        n = len(rows)
        o = torch.zeros(n, 2048, device=dev)
        for e in torch.unique(ids).tolist():
            mask = (ids == e)
            rr, ss = torch.nonzero(mask, as_tuple=True)
            if len(rr) == 0: continue
            rec = sel[e]
            xsub = Xe[rr]
            g = xsub @ recipes[rec]['gate'][e].T; u = xsub @ recipes[rec]['up'][e].T
            h = torch.nn.functional.silu(g)*u
            o[rr] += w[rr, ss].unsqueeze(1) * (h @ recipes[rec]['down'][e].T)
        return o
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
    def eval_sel(sel, idx):
        errs = []
        with torch.no_grad():
            for j0 in range(0, len(idx), 1024):
                rows = idx[j0:j0+1024]
                t = teacher(rows)
                s = rows_out(sel, rows)
                errs.append(((s - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-9)))
        return torch.cat(errs).mean().item()
    def active_bytes(sel):
        # exact expectation over all rows: sum over slots of packed bytes of routed expert / tokens
        selb = np.array([pb[sel[e]] for e in range(256)])
        total = 0.0; ntok = 0
        Ic = It.cpu().numpy()
        # sample for speed: use every 4th row
        tot = selb[Ic].sum() / len(Ic)
        return float(tot)  # bytes per token (8 slots)
    def package_bytes(sel):
        return float(sum(pb[sel[e]] for e in range(256)))

    lr = {'packed_bytes_per_expert': pb}
    for rec in ['q2_K','q3_K','q4_K']:
        sel = [rec]*256
        lr[f'uniform_{rec}'] = dict(val=eval_sel(sel, va), active_bytes_per_token=active_bytes(sel), package_bytes=package_bytes(sel))
    for frac, tag in [(64, 'hot25'), (128, 'hot50')]:
        sel = np.array(['q2_K']*256, dtype=object)
        for e in order[:frac].tolist(): sel[e] = 'q4_K'
        lr[tag] = dict(val=eval_sel(list(sel), va), active_bytes_per_token=active_bytes(list(sel)), package_bytes=package_bytes(list(sel)),
                       byte_ratio_vs_uniform_q3=package_bytes(list(sel))/(pb['q3_K']*256))
    # sensitivity allocation: q4 to experts with highest q3 quantization error energy (not frequency)
    # sensitivity proxy: mean per-expert output error under uniform q3 on train rows — expensive; use weight-space error norm proxy instead
    sens = torch.zeros(256, device=dev)
    for e in range(256):
        sens[e] = ((recipes['q3_K']['down'][e] - WdT[e]).norm() / WdT[e].norm()).item()
    order_sens = torch.argsort(-sens)
    sel_s = np.array(['q2_K']*256, dtype=object)
    for e in order_sens[:128].tolist(): sel_s[e] = 'q4_K'
    lr['sens50'] = dict(val=eval_sel(list(sel_s), va), active_bytes_per_token=active_bytes(list(sel_s)), package_bytes=package_bytes(list(sel_s)),
                        byte_ratio_vs_uniform_q3=package_bytes(list(sel_s))/(pb['q3_K']*256))
    # coverage stat: fraction of slots served by hot64/128
    hotset = set(order[:64].tolist())
    cov64 = float(np.mean([1.0 if int(e) in hotset else 0.0 for e in It.cpu().numpy().flatten()]))
    lr['slot_coverage_hot64'] = cov64
    out['layers'][str(L)] = lr
    print(f'L{L} done {time.time()-t0:.0f}s', flush=True)
    del Xt, recipes, WgT, WuT, WdT
    torch.cuda.empty_cache()

json.dump(out, open('/home/ubuntu/work/devin2/h20_multilayer.json','w'), indent=1)
print('DONE', f'{time.time()-t0:.0f}s')
