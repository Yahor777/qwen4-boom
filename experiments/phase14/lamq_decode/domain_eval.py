import sys, json
import numpy as np
import torch
import torch.nn.functional as TF
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/src')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase6/entropy_expert_coding')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase8/width_adaptive')
from pathlib import Path
from phase6_core import load_layer_activation, routing_probs
import run_phase8_width_oracle as p8
from qwen4boom.hf_stream import HfStreamingCheckpoint

ROOT = Path('/home/ubuntu/repos/qwen4-boom')
dump = ROOT / 'data/phase8_activation_dump_full'
layer = 10
x, ids = load_layer_activation(dump, layer)
x = x.float()
rows_total = len(x)
ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, str(ROOT / 'data/phase5_hf_cache'))
doc_ids, row_domain, docs, _n, csha, lsha = p8.exact_document_map(
    rows_total, dump / 'capture_corpus.txt', dump / 'capture_tokenizer.json', dump / 'capture_corpus.txt.domains')
_assign, rows_by_split, domain_details, _ex, _sm = p8.document_splits(doc_ids, row_domain, rows_total)
val_rows = rows_by_split['validation']
xe = x[val_rows].float()
val_ids = ids[val_rows]
rb = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
router = torch.tensor(p8.tensor_bytes_to_float32(rb, "BF16").reshape(256, 2048), dtype=torch.float32)
probs = routing_probs(xe, val_ids, router)

INTER = 512
def load(base):
    g = torch.from_numpy(np.ascontiguousarray(np.fromfile(f'{base}/blk.10.ffn_gate_exps.weight.f32', dtype=np.float32).reshape(256, 512, 2048)))
    u = torch.from_numpy(np.ascontiguousarray(np.fromfile(f'{base}/blk.10.ffn_up_exps.weight.f32', dtype=np.float32).reshape(256, 512, 2048)))
    d = torch.from_numpy(np.ascontiguousarray(np.fromfile(f'{base}/blk.10.ffn_down_exps.weight.f32', dtype=np.float32).reshape(256, 2048, 512)))
    return g, u, d

def expert_outputs(xe, g, u, d):
    """(256, rows, 2048) outputs"""
    outs = torch.zeros(256, len(xe), 2048)
    for e in range(256):
        zg = xe @ g[e].T; zu = xe @ u[e].T
        h = TF.silu(zg) * zu
        outs[e] = h @ d[e].T
    return outs

def reroute(xe, router, keep):
    """Deployed-model routing: logits over kept experts only, top-8 reselected, softmax renormalized."""
    logits = xe @ router.T
    kmask = torch.full((256,), float('-inf'))
    for e in keep:
        kmask[e] = 0.0
    logits = logits + kmask[None, :]
    lg = logits - logits.max(dim=1, keepdim=True).values
    pr = torch.exp(lg)
    pr = pr / pr.sum(dim=1, keepdim=True)
    top = pr.topk(8, dim=1)
    ids = top.indices
    pv = top.values / top.values.sum(dim=1, keepdim=True).clamp_min(1e-30)
    return pv, ids


def mixture(outs, probs, ids, keep=None):
    pr = probs.clone()
    out = torch.zeros(len(pr), 2048)
    for j in range(8):
        for e in range(256):
            sel = (ids[:, j] == e).nonzero().flatten()
            if len(sel):
                out[sel] += pr[sel, j:j+1] * outs[e][sel]
    return out

print('loading originals+reference', flush=True)
# teacher reference: original BF16 experts
gk, uk, dk = [], [], []
import time; t0=time.time()
outs_ref = torch.zeros(256, len(xe), 2048)
# load original weights expert by expert (only those needed: union of val routed)
union = sorted(set(val_ids.flatten().tolist()))
print('union experts', len(union), flush=True)
for e in union:
    g, u, d, _1, _2 = p8.load_bf16_expert(ck, layer, e)
    gt = torch.tensor(g); ut = torch.tensor(u); dt = torch.tensor(d)
    zg = xe @ gt.T; zu = xe @ ut.T
    outs_ref[e] = (TF.silu(zg) * zu) @ dt.T
print('ref built', round(time.time()-t0,1), flush=True)
ref_mix = mixture(outs_ref, probs, val_ids)

sel = json.load(open(ROOT / 'results/phase12/moe_quality/SELECTED_EXPERTS.json'))
res = {}
for name, base in (('lamq256', '/tmp/p14/lamq/deq_l10'), ('gsq256', '/tmp/p12/iq2s')):
    print('loading', name, flush=True)
    g, u, d = load(base)
    outs = expert_outputs(xe, g, u, d)
    variants = {name: mixture(outs, probs, val_ids)}
    if name == 'gsq256':
        for selname in ('frequency_k224', 'influence_k224'):
            keep = set(sel[selname]['experts'])
            pv, pi = reroute(xe, router, keep)
            variants[f'gsq_prune_{selname}'] = mixture(outs, pv, pi)
    for vname, mix in variants.items():
        err = ((mix - ref_mix).norm(dim=1) / ref_mix.norm(dim=1).clamp_min(1e-20)).numpy()
        bydom = {}
        vd = [row_domain[r] for r in val_rows]
        for dom in sorted(set(vd)):
            idx = [i for i, dd in enumerate(vd) if dd == dom]
            if len(idx) >= 20:
                bydom[dom] = dict(mean=float(err[idx].mean()), n=len(idx))
        res[vname] = dict(mean=float(err.mean()), p90=float(np.quantile(err, 0.9)), by_domain=bydom)
        print(vname, 'val mean', round(res[vname]['mean'], 4), flush=True)
json.dump(res, open('/tmp/p14/domain_eval_l10.json', 'w'), indent=1)
print('DONE')
