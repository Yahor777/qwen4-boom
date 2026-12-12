#!/usr/bin/env python3
"""Exact single-tile deletion sensitivity refinement for block64 pilot.

The primary screen uses first-order input-weighted tile energy.  This script
measures the exact output delta caused by deleting each tile independently,
then uses that stronger oracle ranking for a combined multi-tile mask.  It is
still optimistic because interactions between simultaneously deleted tiles are
not re-optimized.
"""
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.constants import GGMLQuantizationType
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('screen_bs', BASE / 'screen_blocksparse.py')
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def tile_restore_sensitivity(x, gu, down, b):
    g = gu[:512]
    u = gu[512:]
    pg = x @ g.T
    pu = x @ u.T
    h = bs.silu(pg) * pu
    y = h @ down.T
    ynorm2 = np.maximum(np.sum(y * y, axis=1), 1e-12)
    obg = g.shape[0] // b
    ibg = g.shape[1] // b
    impg = np.zeros((obg, ibg), dtype=np.float64)
    impu = np.zeros_like(impg)
    for ob in range(obg):
        cs = slice(ob*b, (ob+1)*b)
        for ib in range(ibg):
            bi = slice(ib*b, (ib+1)*b)
            dpg = -(x[:, bi] @ g[cs, bi].T)
            h2 = bs.silu(pg[:, cs] + dpg) * pu[:, cs]
            dh = h2 - h[:, cs]
            dy = dh @ down[:, cs].T
            impg[ob, ib] = np.mean(np.sum(dy*dy, axis=1) / ynorm2)
            dpu = -(x[:, bi] @ u[cs, bi].T)
            h2 = bs.silu(pg[:, cs]) * (pu[:, cs] + dpu)
            dh = h2 - h[:, cs]
            dy = dh @ down[:, cs].T
            impu[ob, ib] = np.mean(np.sum(dy*dy, axis=1) / ynorm2)
    obd = down.shape[0] // b
    ibd = down.shape[1] // b
    impd = np.zeros((obd, ibd), dtype=np.float64)
    for ob in range(obd):
        os_ = slice(ob*b, (ob+1)*b)
        for ib in range(ibd):
            cs = slice(ib*b, (ib+1)*b)
            dy = -(h[:, cs] @ down[os_, cs].T)
            impd[ob, ib] = np.mean(np.sum(dy*dy, axis=1) / ynorm2)
    return [impg, impu, impd]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    b = 64
    retentions = [0.75, 0.5, 0.25, 0.125, 0.03125]
    z = np.load(bs.CAPTURE, allow_pickle=True)
    x_all = z['hidden_inputs_to_routed_experts_f16'].astype(np.float32)
    ids_all = z['captured_top8_ids'].astype(np.int32)
    probs_all = z['recomputed_top8_probs_normalized_f16'].astype(np.float32)
    seq = z['sequence_id'].astype(np.int32)
    train_row = seq <= 2
    test_row = seq >= 3
    train_counts = Counter(map(int, ids_all[train_row].ravel()))
    test_counts = Counter(map(int, ids_all[test_row].ravel()))
    experts = [e for e, n in train_counts.most_common() if n >= 3 and test_counts.get(e, 0) >= 1][:32]
    slots = defaultdict(list)
    for i in range(ids_all.shape[0]):
        for k in range(8):
            slots[int(ids_all[i, k])].append((i, k))
    reader = GGUFReader(bs.MODEL)
    tg = next(x for x in reader.tensors if x.name == 'blk.10.ffn_gate_up_exps.weight')
    td = next(x for x in reader.tensors if x.name == 'blk.10.ffn_down_exps.weight')
    rows = []
    for e in experts:
        ent = slots[e]
        tr_idx = [(i, k) for i, k in ent if train_row[i]]
        te_idx = [(i, k) for i, k in ent if test_row[i]]
        xtr = np.stack([x_all[i] for i, k in tr_idx])
        xte = np.stack([x_all[i] for i, k in te_idx])
        wte = np.array([probs_all[i, k] for i, k in te_idx], dtype=np.float32)
        gu = dequantize(np.asarray(tg.data[e]), GGMLQuantizationType.Q3_K)
        down = dequantize(np.asarray(td.data[e]), GGMLQuantizationType.Q3_K)
        shapes = [gu[:512].shape, gu[512:].shape, down.shape]
        yref = bs.forward(xte, gu, down)
        st = time.time()
        imps_train = tile_restore_sensitivity(xtr, gu, down, b)
        imps_test = tile_restore_sensitivity(xte, gu, down, b)
        print(f'expert {e} exact sensitivity {time.time()-st:.3f}s', flush=True)
        for r in retentions:
            row = {'expert': e, 'block': b, 'retention_target': r, 'train_slots': len(tr_idx), 'test_slots': len(te_idx)}
            for name, imps in [('train_exact_delete', imps_train), ('test_oracle_exact_delete_optimistic', imps_test)]:
                masks, kc = bs.masks_from_importance(imps, shapes, b, r)
                ys = bs.forward(xte, gu, down, masks)
                er = bs.relerr(ys, yref)
                row[name+'_rel_mean'] = float(np.mean(er))
                row[name+'_rel_weighted'] = float(np.sum(er*wte)/max(np.sum(wte),1e-12))
                row[name+'_rel_p90'] = float(np.quantile(er,0.9))
                row['kept_tile_counts'] = kc
            rows.append(row)
    agg = []
    for r in retentions:
        out = {'block': b, 'retention_target': r}
        rows_r = [row for row in rows if row['retention_target'] == r]
        for f in ['train_exact_delete_rel_mean','test_oracle_exact_delete_optimistic_rel_mean']:
            vals=[row[f] for row in rows_r]
            valsw=[]
            for row in rows_r:valsw.extend([row[f]]*row['test_slots'])
            out[f+'_expertmean']=float(np.mean(vals))
            out[f+'_slotweighted_mean']=float(np.mean(valsw))
        agg.append(out)
    artifact = {
        'schema':'qwen4boom.blocksparse-exact-tile-sensitivity.v1',
        'status':'OPTIMISTIC_SINGLE_DELETE_ORACLE_REFINEMENT_NOT_RUNTIME_PROOF',
        'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'elapsed_sec':time.time()-t0,
        'model':{'path':bs.MODEL,'sha256':'803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2'},
        'capture':{'path':bs.CAPTURE,'sha256':sha256_file(bs.CAPTURE)},
        'script_sha256':sha256_file(__file__),
        'method':'exact independent single-tile deletion output delta; combined masks are optimistic because interactions are not re-optimized',
        'experts':experts,
        'aggregate':agg,
        'rows':rows,
        'cloud_resources':bs.sample_resources(),
    }
    out=BASE/'blocksparse_exact_tile_sensitivity_l10_b64.json'
    out.write_text(json.dumps(artifact,indent=2,sort_keys=True))
    print(json.dumps({'out':str(out),'rows':len(rows),'aggregate':agg,'elapsed_sec':artifact['elapsed_sec']},indent=2))

if __name__=='__main__':
    main()
