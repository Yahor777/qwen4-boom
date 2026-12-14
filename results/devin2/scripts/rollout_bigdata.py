"""retrain bank16 with expanded capture data (capture_big full docs) — scaling experiment.
merges capture/ (truncated, all docs) with capture_big/ (full-length train docs)."""
import torch, numpy as np, json, sys, time, os
sys.path.insert(0, '/home/ubuntu/work/devin2')
import rollout_lib as RL
import pilot_build_errors
from parse_capture import parse_xfile, parse_tfile

dev = 'cuda'
t0 = time.time()
CAPBIG = '/home/ubuntu/work/devin2/capture_big'
data, docs = RL.load_all()
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}

# augment with big captures
def load_big(layer):
    Xs, Is, Ls, Ds, dcs = [], [], [], [], []
    for ddir in sorted(os.listdir(CAPBIG)):
        p = f'{CAPBIG}/{ddir}'
        if not os.path.exists(f'{p}/done'): continue
        xf = f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not os.path.exists(xf): continue
        recs = parse_xfile(xf)
        X = np.concatenate([np.array(r[0], dtype=np.float32) for r in recs], 0)
        I = np.concatenate([np.array(r[1], dtype=np.int32) for r in recs], 0)
        lg = parse_tfile(f'{p}/t_ffn_moe_logits-{layer}.bin')
        L = np.concatenate([np.frombuffer(d, dtype=np.float32).reshape(ne1, ne0) for ne0,ne1,_,d in lg], 0)
        n = min(len(X), len(L))
        Xs.append(X[:n]); Is.append(I[:n]); Ls.append(L[:n])
        Ds.append(np.full(n, ddir, dtype=object))
    if not Xs: return None
    return np.concatenate(Xs,0), np.concatenate(Is,0), np.concatenate(Ls,0), np.concatenate(Ds,0)

big = {}
for L in RL.LAYERS:
    r = load_big(L)
    if r is not None: big[L] = r
print('big capture layers loaded:', list(big.keys()), 'rows L0:', big[0][0].shape[0] if 0 in big else 0, flush=True)

# merge: big rows are all train docs -> append to train pool
for L in RL.LAYERS:
    if L not in big: continue
    Xb, Ib, Lb, Db = big[L]
    data[L]['X'] = torch.cat([data[L]['X'], torch.from_numpy(Xb).float()], 0)
    data[L]['I'] = torch.cat([data[L]['I'], torch.from_numpy(Ib).long()], 0)
    data[L]['Lg'] = torch.cat([data[L]['Lg'], torch.from_numpy(Lb).float()], 0)
    data[L]['split'] = np.concatenate([data[L]['split'], np.full(len(Xb), 'train')])
    print(f'L{L} total rows now {data[L]["X"].shape[0]}', flush=True)

# teacher outputs for big rows: recompute for ALL rows (cache invalid since rows changed)
Touts = {}
for L in RL.LAYERS:
    cache = f'{RL.PILOT}/teacher_out_big_L{L}.pt'
    if os.path.exists(cache):
        Touts[L] = torch.load(cache, weights_only=False)
    else:
        # reuse existing cache for first 25856 rows, compute rest
        old = torch.load(f'{RL.PILOT}/teacher_out_L{L}.pt', weights_only=False)
        nold = old.shape[0]
        nall = data[L]['X'].shape[0]
        b16 = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
        Wg = b16['gate'].float().to(dev); Wu = b16['up'].float().to(dev); Wd = b16['down'].float().to(dev)
        X = data[L]['X']; Ids = data[L]['I']; lg = data[L]['Lg']
        probs = torch.softmax(lg, 1)
        w8 = torch.gather(probs, 1, Ids); w8 = w8 / w8.sum(1, keepdim=True)
        out = torch.zeros(nall, 2048)
        out[:nold] = old
        bs = 2048
        for s in range(nold, nall, bs):
            e = min(s+bs, nall)
            Xe = X[s:e].to(dev); ids = Ids[s:e].to(dev); w = w8[s:e].to(dev)
            o = torch.zeros(e-s, 2048, device=dev)
            for ex in torch.unique(ids).tolist():
                mask = (ids == ex)
                rr, ss = torch.nonzero(mask, as_tuple=True)
                if len(rr)==0: continue
                x = Xe[rr]
                h = torch.nn.functional.silu(x @ Wg[ex].T) * (x @ Wu[ex].T)
                o[rr] += w[rr, ss].unsqueeze(1) * (h @ Wd[ex].T)
            out[s:e] = o.cpu()
        torch.save(out, cache)
        Touts[L] = out
        del Wg, Wu, Wd; torch.cuda.empty_cache()
    print(f'teacher big L{L} ready {time.time()-t0:.0f}s', flush=True)

splits = data[0]['split']
tr_rows = torch.nonzero(torch.from_numpy(splits=='train')).squeeze(1)
va_rows = torch.nonzero(torch.from_numpy(splits=='val')).squeeze(1)
print(f'train {len(tr_rows)} val {len(va_rows)} — scaling experiment start', flush=True)

students = {}
for L in RL.LAYERS:
    b16 = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
    Ids = data[L]['I'][:25856]
    cnt = torch.zeros(256)
    for e in range(256): cnt[e] = (Ids==e).sum()
    top = torch.topk(cnt, 16).indices
    init = dict(gate=b16['gate'][top].float(), up=b16['up'][top].float(), down=b16['down'][top].float())
    students[L] = RL.BankStudent(B=16, k=4, r=16, init_experts=init).to(dev)

params = [p for L in RL.LAYERS for p in students[L].parameters()]
opt = torch.optim.Adam(params, lr=3e-4)

def evalset(rows):
    with torch.no_grad():
        rl, acc = RL.rollout_chain(students, data, Touts, rows, teacher_forced=False)
        per_layer = {}
        for L in RL.LAYERS:
            d = rl[L]['delta']; t = rl[L]['t_out']
            per_layer[L] = (d.pow(2).sum(1).mean() / t.pow(2).sum(1).mean()).item()
        tsum = sum(Touts[L][rows].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
        chain = (acc.pow(2).sum(1).mean() / tsum).item()
    return per_layer, chain

bs = 1024
nsteps = 3000
log = []
for step in range(nsteps):
    idx = tr_rows[torch.randint(0, len(tr_rows), (bs,))]
    rl, acc = RL.rollout_chain(students, data, Touts, idx, teacher_forced=False)
    tsum = sum(Touts[L][idx].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
    loss = acc.pow(2).sum(1).mean() / tsum
    loss = loss + 0.2 * sum(rl[L]['delta'].pow(2).sum(1).mean() / rl[L]['t_out'].pow(2).mean() for L in RL.LAYERS)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == nsteps-1:
        pl, chain = evalset(va_rows[:2048])
        print(f'step {step} loss {loss.item():.4f} val chain {chain:.4f} perlayer {pl}', flush=True)
        log.append(dict(step=step, loss=loss.item(), val_chain=chain))

pl, chain = evalset(va_rows)
pltr, chaintr = evalset(tr_rows[:4096])
result = dict(arch='bank16', mode='rollout-bigdata', final_val_chain=chain, train_chain=chaintr,
              per_layer={str(k):v for k,v in pl.items()}, log=log, walltime=time.time()-t0,
              train_rows=len(tr_rows), val_rows=len(va_rows))
json.dump(result, open('/home/ubuntu/work/devin2/rollout_bigdata.json','w'), indent=1)
torch.save({L: students[L].state_dict() for L in RL.LAYERS}, '/home/ubuntu/work/devin2/rollout_bigdata.weights.pt')
print('SAVED rollout_bigdata.json', flush=True)
