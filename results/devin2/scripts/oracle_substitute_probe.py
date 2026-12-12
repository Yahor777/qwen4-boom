# decisive cheap bound: oracle per-token best-substitute among retained experts
# upper-bounds ANY remapping/absorption scheme without weight updates
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
from pilot_build_errors import load_layer_rows
torch.set_num_threads(28)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 10
X, I, Lg, D, docs = load_layer_rows(L)
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}
row_split = np.array([splitmap.get(docs[di],'?') for di in D])
Xt = torch.from_numpy(X).float(); It = torch.from_numpy(I).long()
lg = torch.from_numpy(Lg).float()
probs_full = torch.softmax(lg, dim=1)
w8 = torch.gather(probs_full, 1, It); w8 = w8/w8.sum(dim=1, keepdim=True)
b16 = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{L}_experts.pt', map_location='cpu', weights_only=False)
Wg16, Wu16, Wd16 = b16['gate'].float().to(dev), b16['up'].float().to(dev), b16['down'].float().to(dev)
wfreq = torch.load('/home/ubuntu/work/devin2/pilot/l10_expert_freq.pt', weights_only=False)['wfreq'] if __import__('os').path.exists('/home/ubuntu/work/devin2/pilot/l10_expert_freq.pt') else None
va_idx = torch.nonzero(torch.from_numpy(row_split == 'val')).squeeze(1)
# sample 1500 val rows for oracle probe
sample = va_idx[torch.randperm(len(va_idx))[:1500]]
print('sample rows', len(sample), 'device', dev)

def fwd_e(e, Xe):
    g = Xe @ Wg16[e].T; u = Xe @ Wu16[e].T
    h = torch.nn.functional.silu(g)*u
    return h @ Wd16[e].T

Xs = Xt[sample].to(dev)  # [n,2048]
Is = It[sample].to(dev)
Ws = w8[sample].to(dev)
n = len(Xs)
res = {}
t0 = time.time()
for R in [64, 32]:
    retained = torch.topk(wfreq, R).indices.to(dev)
    ret_mask = torch.zeros(256, dtype=torch.bool, device=dev); ret_mask[retained] = True
    # outputs of ALL retained experts on sample tokens: [R, n, 2048] — r64: 64*1500*2048*4 = 786MB fp32 GPU — ok for R64 fp16 half
    print(f'R{R}: computing {R} expert outputs on {n} tokens...')
    outs = torch.zeros(R, n, 2048, dtype=torch.float16, device=dev)
    for ri, e in enumerate(retained.tolist()):
        outs[ri] = fwd_e(e, Xs).half()
    # for each slot in each row: true output of assigned expert, then oracle substitute error
    # compute true assigned outputs
    err_ratios = []
    cosmeans = []
    evict_frac = 0; cnt = 0
    for j0 in range(0, n, 256):
        rows = slice(j0, min(j0+256, n))
        nb = rows.stop - rows.start
        ids_b = Is[rows]  # [nb,8]
        for s in range(8):
            e_ids = ids_b[:, s]
            evict = ~ret_mask[e_ids]
            # true outputs of assigned experts: find in retained outputs if retained else compute
            # compute directly per unique expert needed — simpler: forward per unique id
            uniq = torch.unique(e_ids)
            ytrue = torch.zeros(nb, 2048, device=dev)
            for e in uniq.tolist():
                m = e_ids == e
                ytrue[m] = fwd_e(e, Xs[rows][m])
            # oracle substitute: best retained expert minimizing ||y_sub - y_true||
            # outs [R,nb,2048]
            d = ((outs[:, rows] - ytrue.unsqueeze(0)).float().norm(dim=2))  # [R, nb]
            best, bi = d.min(0)
            yn = ytrue.norm(dim=1).clamp_min(1e-9)
            ratio = (best/yn)
            # cross-expert output cosine for context: cosine between random retained pairs
            err_ratios.append(ratio[evict].cpu())
            evict_frac += evict.float().sum().item(); cnt += nb
    er = torch.cat(err_ratios)
    print(f'R{R}: oracle best-substitute rel error (evicted slots): mean {er.mean().item():.4f} p50 {er.median().item():.4f} p90 {er.quantile(0.9).item():.4f}; evicted slot frac {evict_frac/cnt/8:.3f} ({time.time()-t0:.0f}s)')
    res[f'oracle_R{R}'] = dict(mean=er.mean().item(), p50=er.median().item(), p90=er.quantile(0.9).item(), evicted_frac=evict_frac/cnt/8)
    del outs
    torch.cuda.empty_cache() if dev=='cuda' else None
json.dump(res, open('/home/ubuntu/work/devin2/oracle_substitute.json','w'), indent=1)
print('DONE')
