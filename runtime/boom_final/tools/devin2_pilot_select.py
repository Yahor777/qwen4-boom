#!/usr/bin/env python3
"""Devin2 controlled compression pilot — stage 2: byte-exact allocation comparison.

Fixes vs legacy MRCA pilot:
- norm_w router weights (p_e/sum_top8) from dumped runtime logits [coordinator evidence]
- identical eligibility rule for upgrade and downgrade candidacy
- mutually exclusive up/down lists enforced by construction for ALL methods
- greedy downgrade uses least-positive marginal (damage), not most-negative
- document-disjoint train/val/test splits (not contiguous chunks)
- exact marginal 2<r,d>+||d||^2 vs independent comparison at identical byte budget
"""
import sys, os, json, time, random
import numpy as np, torch
torch.set_num_threads(16)

def run(layer):
    t0 = time.time()
    D = f'/home/ubuntu/work/devin2/pilot/l{layer}'
    c = torch.load(f'{D}/core_cache.pt', map_location='cpu', weights_only=False)
    meta = json.load(open(f'{D}/errorcache_meta.json'))
    tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
    docs = c['docs']; docidx = c['docidx'] if isinstance(c['docidx'], np.ndarray) else c['docidx'].numpy()
    split_of = {}
    for i, d in enumerate(docs):
        split_of[i] = tm[d]['split']
    sarr = np.array([split_of[i] for i in docidx], dtype=object)
    train_rows = np.where(sarr == 'train')[0]
    val_rows = np.where(sarr == 'val')[0]
    test_rows = np.where(sarr == 'test')[0]
    nrows = len(docidx)
    print(f'layer{layer} rows {nrows} train {len(train_rows)} val {len(val_rows)} test {len(test_rows)}', flush=True)

    true_y = c['true_y'].float()
    res_q3 = c['res_q3'].float()
    locs = c['locs']
    stats = c['stats']
    nassign = nrows*8
    Dmem = {k: np.memmap(f'{D}/delta_{k2}.bin', dtype=np.float32, mode='r', shape=(nassign,2048))
            for k, k2 in [('q4_K','q4'), ('q2_K','q2')]}
    Dtorch = {k: torch.from_numpy(np.array(v)) for k, v in Dmem.items()}  # may be large; nassign*2048*4
    # byte ledger
    bpp = meta['bytes_per_expert']
    upcost = bpp['q4_K'] - bpp['q3_K']
    downsave = bpp['q3_K'] - bpp['q2_K']
    best = None
    for nu in range(1, 257):
        nd = round(nu*upcost/downsave)
        if 0 < nd <= 256:
            err = abs(nu*upcost - nd*downsave)
            if best is None or err < best[0]: best = (err, nu, nd)
    errq, nup, ndown = best
    print('bytes_per_expert', bpp, 'quota up', nup, 'down', ndown, 'byte err', errq, flush=True)

    # train assignments per expert
    trainset = set(train_rows.tolist())
    def rows_train(e):
        rr, pp = locs[e]
        m = np.isin(rr, train_rows)
        return rr[m], pp[m]
    acount = np.zeros(256, dtype=np.int64)
    for e in range(256):
        rr, pp = locs[e]
        acount[e] = int(np.isin(rr, train_rows).sum())
    MINASSIGN = 32
    eligible = {e for e in range(256) if acount[e] >= MINASSIGN}
    print('eligible experts', len(eligible), flush=True)

    Atrain = torch.zeros(nrows, 2048)
    def marginal(A, e, typ):
        rr, pp = rows_train(e)
        if len(rr) == 0: return float('inf')
        aidx = torch.from_numpy(rr*8+pp)
        rows = torch.from_numpy(rr)
        d = Dtorch[typ][aidx]
        return float((2*(A[rows]*d).sum() + (d*d).sum()).item())
    def delta_rows(e, typ):
        rr, pp = locs[e]
        aidx = torch.from_numpy((rr*8+pp).astype(np.int64))
        return torch.from_numpy(rr.astype(np.int64)), Dtorch[typ][aidx]

    def greedy(nselect, typ, base_res, mode, forbid):
        # mode 'benefit': most negative marginal; 'damage': least positive marginal
        A = base_res.clone()
        mask = torch.zeros(nrows, dtype=torch.bool); mask[train_rows] = True
        A[~mask] = 0
        selected = []
        for step in range(nselect):
            vals = []
            for e in range(256):
                if e in forbid or e in selected or e not in eligible: continue
                if len(locs[e][0]) == 0: continue
                vals.append((marginal(A, e, typ), e))
            if not vals: break
            vals.sort(key=lambda z: z[0])
            if mode == 'benefit':
                m, e = vals[0]
            else:  # damage: pick least positive; if all negative pick closest to zero (least beneficial noise exploit)
                pos = [v for v in vals if v[0] >= 0]
                if pos:
                    m, e = pos[0] if abs(pos[0][0]) < abs(pos[-1][0]) else (pos[0] if pos[0][0] < pos[-1][0] else pos[-1])
                    m, e = min(pos, key=lambda z: z[0])
                else:
                    m, e = max(vals, key=lambda z: z[0])  # least negative = least noise exploitation
            rows, d = delta_rows(e, typ)
            upd = torch.zeros(nrows, 2048)
            upd.index_add_(0, rows, d)
            A = A + upd
            A[~mask] = 0
            selected.append(e)
        return selected

    def eval_selection(up, down, label):
        S = torch.zeros(nrows, 2048)
        for e in up:
            rows, d = delta_rows(e, 'q4_K'); S.index_add_(0, rows, d)
        for e in down:
            rows, d = delta_rows(e, 'q2_K'); S.index_add_(0, rows, d)
        R = res_q3 + S
        out = {'label': label, 'up': sorted(up), 'down': sorted(down),
               'overlap': len(set(up) & set(down))}
        for nm, rows in [('train', train_rows), ('val', val_rows), ('test', test_rows)]:
            rr = torch.from_numpy(rows.astype(np.int64))
            num = (R[rr]**2).sum().item(); den = (true_y[rr]**2).sum().item()
            out[nm+'_rel'] = num/den
        return out

    # baselines
    zero = torch.zeros(nrows, 2048)
    base = {}
    for nm, rows in [('train', train_rows), ('val', val_rows), ('test', test_rows)]:
        rr = torch.from_numpy(rows.astype(np.int64))
        base[nm+'_rel'] = (res_q3[rr]**2).sum().item()/(true_y[rr]**2).sum().item()
    print('uniform q3 baseline', base, flush=True)
    # uniform q2 and q4 references
    for typ, key in [('q2_K','res_q2'), ('q4_K','res_q4')]:
        r = c[key].float()
        print('uniform', typ, {nm: float((r[torch.from_numpy(rows.astype(np.int64))]**2).sum().item()/(true_y[torch.from_numpy(rows.astype(np.int64))]**2).sum().item()) for nm, rows in [('train',train_rows),('val',val_rows),('test',test_rows)]}, flush=True)

    # method 1: independent per-expert train losses
    trmask_stats = {}
    # recompute train-only independent losses from stats? stats losses used all rows. redo train-only using deltas:
    ind_loss = {}
    for e in range(256):
        rr, pp = rows_train(e)
        if len(rr) == 0:
            ind_loss[e] = {'up_benefit': 0.0, 'down_cost': float('inf')}
            continue
        aidx = torch.from_numpy((rr*8+pp).astype(np.int64))
        d4 = Dtorch['q4_K'][aidx]; d2 = Dtorch['q2_K'][aidx]
        # independent approx: error change ~ ||d||^2 only (ignores interaction with residual)
        ind_loss[e] = {'up_benefit': -(d4*d4).sum().item(), 'down_cost': (d2*d2).sum().item()}
    pool = sorted(eligible)
    up_ind = sorted(pool, key=lambda e: ind_loss[e]['up_benefit'])[:nup]
    forbid_after_up = set(up_ind)
    down_ind = sorted([e for e in pool if e not in forbid_after_up], key=lambda e: ind_loss[e]['down_cost'])[:ndown]
    # method 2: frequency control. The control must be train-only; using mass
    # aggregated over validation/test rows leaks the evaluation split.
    w8 = c['w8'].float() if isinstance(c.get('w8'), torch.Tensor) else torch.tensor(c['w8'], dtype=torch.float32)
    mass = {}
    for e in range(256):
        rr, pp = rows_train(e)
        mass[e] = float(w8[torch.from_numpy(rr.astype(np.int64)), torch.from_numpy(pp.astype(np.int64))].sum().item()) if len(rr) else 0.0
    up_freq = sorted(pool, key=lambda e: -mass.get(e, 0))[:nup]
    down_freq = sorted([e for e in pool if e not in set(up_freq)], key=lambda e: mass.get(e, 0))[:ndown]
    # method 3: exact greedy mrca fixed
    print('greedy up start', flush=True)
    up_mrca = greedy(nup, 'q4_K', res_q3, 'benefit', forbid=set())
    res_after = res_q3.clone()
    for e in up_mrca:
        rows, d = delta_rows(e, 'q4_K'); res_after.index_add_(0, rows, d)
    print('greedy down start', flush=True)
    down_mrca = greedy(ndown, 'q2_K', res_after, 'damage', forbid=set(up_mrca))
    # random controls
    rng = random.Random(391)
    randres = []
    pooll = sorted(eligible)
    for z in range(16):
        ups = rng.sample(pooll, nup)
        downs = rng.sample([e for e in pooll if e not in set(ups)], ndown)
        randres.append(eval_selection(ups, downs, 'random'))
    med = {k: float(np.median([r[k] for r in randres])) for k in ['train_rel','val_rel','test_rel']}
    results = [eval_selection(up_mrca, down_mrca, 'mrca_fixed_greedy'),
               eval_selection(up_ind, down_ind, 'independent_weighted'),
               eval_selection(up_freq, down_freq, 'frequency_control')]
    out = {'schema': 'qwen4boom.devin2-controlled-pilot.v1', 'layer': layer, 'rows': nrows,
           'splits': {'train': len(train_rows), 'val': len(val_rows), 'test': len(test_rows),
                      'rule': 'document-disjoint; each document wholly in one split'},
           'router_weights': 'softmax over dumped runtime logits, normalized over top8 (norm_w); capture rows must pass strict type/alignment validation',
           'eligibility': f'min {MINASSIGN} train assignments, same for up/down candidacy; up/down mutually exclusive for all methods',
           'bytes_per_expert': bpp, 'quota': {'up': nup, 'down': ndown, 'byte_err': errq},
           'baseline_uniform_q3': base, 'results': results, 'random_median': med,
           'overlap_check': {r['label']: r['overlap'] for r in results},
           'elapsed_sec': time.time()-t0,
           'limitations': ['local mixture objective per layer, not downstream', 'single layer at a time',
                           'no imatrix in quantization recipes', 'greedy not globally optimal', 'results invalid unless capture inventory proves types and parser provenance']}
    json.dump(out, open(f'{D}/pilot_select_results.json','w'), indent=1)
    print(json.dumps({'base': base, 'results': [{k: r[k] for k in ['label','train_rel','val_rel','test_rel','overlap']} for r in results], 'random': med}, indent=1), flush=True)

if __name__ == '__main__':
    run(int(sys.argv[1]))
