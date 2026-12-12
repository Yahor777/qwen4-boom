import sys, numpy as np
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase14/lamq_decode')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase8/width_adaptive')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/src')
from decode import load_safetensors, decode_matrix, rotation_matrix
from qwen4boom.hf_stream import HfStreamingCheckpoint
import run_phase8_width_oracle as p8

ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, '/home/ubuntu/repos/qwen4-boom/data/phase5_hf_cache')
gates = np.fromfile('/tmp/p14/lamq/deq_l10/blk.10.ffn_gate_exps.weight.f32', dtype=np.float32).reshape(256, 512, 2048)
L = load_safetensors('/tmp/p14/lamq/layer_10_packed.safetensors')
rtr2e = list(L['exp.gu.rtr2.eids'][:6]); rtr3e = list(L['exp.gu.rtr3.eids'][:6])
for lbl, eids in (('rtr2', rtr2e), ('rtr3', rtr3e)):
    rels = []
    for e in eids:
        g, u, d, _1, _2 = p8.load_bf16_expert(ck, 10, e)
        a = gates[e].astype(np.float64).ravel(); b = g.astype(np.float64).ravel()
        rels.append(np.linalg.norm(a-b)/np.linalg.norm(b))
    print(lbl, 'weight relL2 gate mean:', round(float(np.mean(rels)), 4), [round(float(r),3) for r in rels])
