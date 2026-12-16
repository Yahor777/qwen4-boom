"""Cross-check the fast CPU path and saliency against eager BF16, real weights."""
import torch
from torch.nn import functional as F

from calibrate import CFG, configure, decoder, forward, tokens_quick, weight


def reference(experts, inputs):
    x, ids, weights = inputs
    experts.inputs = inputs
    stats = torch.zeros(3, 256, dtype=torch.float64)
    for i in ids.unique().tolist():
        row, slot = torch.where(ids == i)
        gate, up = F.linear(x[row], experts.gate_up_proj[i]).chunk(2, -1)
        y = F.linear(experts.act_fn(gate) * up, experts.down_proj[i])
        w = weights[row, slot].double()
        stats[:, i] = torch.stack((torch.tensor(len(row)), w.sum(), (w * y.float().norm(dim=1)).sum()))
    experts.reference = stats


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    ids = tokens_quick[0][:1, :64]
    hidden = F.embedding(ids, weight("embed_tokens.weight")).repeat(1, 1, CFG.hc_count)
    for i in range(4):
        layer = decoder(i)
        hook = layer.mlp.experts.register_forward_pre_hook(reference)
        expected = forward(layer, ids, hidden, 0)
        eager = layer.mlp.experts
        stats = eager.reference
        hook.remove()
        configure(layer)
        actual = forward(layer, ids, hidden, 0)
        measured = layer.mlp.experts.stats
        print(i, "hidden rel L2", ((actual.float() - expected).norm() / expected.float().norm()).item(),
              "count L1", (stats[0] - measured[0]).abs().sum().item(),
              "max gate/saliency errors", (stats[1:] - measured[1:]).abs().amax(1).tolist())
        # Isolate the instrumented reduction from routing changes due to GEMM rounding.
        routed = layer.mlp.experts(*eager.inputs)
        baseline = eager(*eager.inputs)
        fixed = layer.mlp.experts.stats
        torch.testing.assert_close(fixed[:2], stats[:2], rtol=0, atol=0)
        rel = (fixed[2] - stats[2]).abs().sum() / stats[2].sum()
        rel_out = (routed.float() - baseline).norm() / baseline.float().norm()
        print("fixed routes: saliency relative L1", rel.item(), "expert output relative L2", rel_out.item())
        assert rel < 0.01 and rel_out < 0.02
        assert (actual.float() - expected).norm() / expected.float().norm() < 0.03
        hidden = expected
        del layer, eager


if __name__ == "__main__":
    check()
