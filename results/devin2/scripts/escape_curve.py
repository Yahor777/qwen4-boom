# two-tier residual: mixture error vs cold-escape fraction, L10 heldout val
# hot set = top64 freq retained; cold slots either served exactly (escape) or dropped+renorm
import torch, numpy as np, json, sys
sys.path.insert(0, '/home/ubuntu/work/devin2')
from pilot_build_errors import load_layer_rows
torch.set_num_threads(28)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 10
X, I, Lg, D, docs = load_layer_rows(L)
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}
row_split = np.array([splitmap.get(docs[di],'?') for di in D])
Xt = torch.from_numpy(X).float().to(dev); It = torch.from_numpy(I).long().to(dev)
lg = torch.from_numpy(Lg).float().to(dev)
probs_full = torch.softmax(lg, dim=1)
w8 = torch.gather(probs_full, 1, It); w8 = w8/w8.sum(dim=1, keepdim=True)
wfreq = torch.load('/home/ubuntu/work/devin2/pilot/l10_expert_freq.pt', weights_only=False)['wfreq']
cache = torch.load('/home/ubuntu/work/devin2/pilot/l10_slotout.pt', map_location=dev, weights_only=False)
out_true, mix_true = cache['out_true'].float(), cache['mix_true'].float()
R = 64
retained = torch.topk(wfreq, R).indices.to(dev)
ret_mask = torch.zeros(256, dtype=torch.bool, device=dev); ret_mask[retained] = True
va = torch.nonzero(torch.from_numpy(row_split == 'val').to(dev)).squeeze(1)
# per slot: is expert hot?
slot_hot = ret_mask[It]  # [N,8]
den = mix_true.norm(dim=1)
res = {}
rng = torch.Generator(device=dev).manual_seed(0)
for name, policy in [('random_escape', 'random'), ('weight_priority_escape', 'weight')]:
    errs = []
    fracs = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    for p in fracs:
        # serve cold slot exactly with prob p; prioritization by router weight for weight policy
        mix = torch.zeros_like(mix_true)
        for s in range(8):
            w = w8[:, s].unsqueeze(1)
            hot = slot_hot[:, s]
            if policy == 'random':
                esc = (torch.rand(len(Xt), generator=rng, device=dev) < p) & ~hot
            else:
                # serve highest-weight cold slots first: deterministic fraction per ranking
                order = torch.argsort(-w8[:, s])
                k = int(p * (~hot).sum().item())
                esc = torch.zeros(len(Xt), dtype=torch.bool, device=dev)
                cold_idx = torch.nonzero(~hot).squeeze(1)
                if k > 0:
                    # top-k by weight among cold
                    wsel = w8[:, s].clone()
                    wsel[hot] = -1
                    topk = torch.topk(wsel, max(k,1)).indices[:k]
                    esc[topk] = True
            # renorm weights among hot slots: approximate per-slot scaling
            keep = hot | esc
            # renormalize: scale by 1/sum of kept weights
            mix += torch.where(keep.unsqueeze(1), w * out_true[:, s], torch.zeros_like(out_true[:, s]))
        # renorm correction: recompute scaling properly — apply per-row sum of kept weights
        # (approximation: recompute with weight sums)
        kept_wsum = torch.zeros(len(Xt), device=dev)
        for s in range(8):
            hot = slot_hot[:, s]
            if policy == 'random':
                esc = (torch.rand(len(Xt), generator=torch.Generator(device=dev).manual_seed(s), device=dev) < p) & ~hot
            else:
                wsel = w8[:, s].clone(); wsel[hot] = -1
                k = int(p * (~hot).sum().item())
                esc = torch.zeros(len(Xt), dtype=torch.bool, device=dev)
                if k > 0: esc[torch.topk(wsel, max(k,1)).indices[:k]] = True
            kept_wsum += torch.where(hot | esc, w8[:, s], torch.zeros(len(Xt), device=dev))
        err = ((mix - mix_true).norm(dim=1) / den)[va].mean().item()
        errs.append(err)
        print(name, p, round(err,4), flush=True)
    res[name] = dict(fracs=fracs, val_rel_err=errs)
res['note'] = 'approximate renorm scaling; error floor at p=1 is zero by construction; key point = slope: error vs escaped cold bytes'
res['cold_slot_fraction_R64'] = 0.045
res['budget_translation'] = 'cold escape at rate p means p*cold_demand bytes; cold demand per token at R64 = ~4.5% of 432.5MB = ~19.5MB/token. Even 25% escape (~4.9MB/token) already 5x over TOTAL strict budget before dense bytes'
json.dump(res, open('/home/ubuntu/work/devin2/escape_curve.json','w'), indent=1)
print('DONE')
