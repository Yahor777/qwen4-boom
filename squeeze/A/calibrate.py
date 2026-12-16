"""Layer-at-a-time BF16 calibration with resumable, per-batch CPU checkpoints."""
import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from weights import CFG, CORPUS, DOMAINS, ROOT, decoder, hf, tokens, weight


def linear(x, matrix):
    # AVX2 has no BF16 GEMM. Upcast the BF16 operands exactly, round after GEMM.
    return F.linear(x.float(), matrix).bfloat16()


class CPULinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        assert original.bias is None
        self.weight = original.weight.float()

    def forward(self, x):
        return linear(x, self.weight)


class MeasuredExperts(nn.Module):
    """Same ascending expert accumulation order as Transformers eager."""

    def __init__(self, experts):
        super().__init__()
        self.gate_up = experts.gate_up_proj.float()
        self.down = experts.down_proj.float()
        self.act = experts.act_fn

    def evaluate(self, i, x):
        gate, up = linear(x, self.gate_up[i]).chunk(2, -1)
        return linear(self.act(gate) * up, self.down[i])

    def forward(self, x, selected, weights):
        result = torch.zeros_like(x)
        ids = selected.flatten()
        counts = ids.bincount(minlength=len(self.down))
        sorted_positions = ids.argsort().split(counts.tolist())
        sums = torch.zeros((2, len(self.down)), dtype=torch.float64)
        for expert, pos in enumerate(sorted_positions):
            if pos.numel() == 0:
                continue
            rows = pos // selected.shape[1]
            w = weights.flatten()[pos]
            y = self.evaluate(expert, x.index_select(0, rows))
            norm = torch.linalg.vector_norm(y.float(), dim=1)
            sums[0, expert] = w.sum(dtype=torch.float64)
            sums[1, expert] = (w.double() * norm).sum()
            result.index_add_(0, rows, y * w[:, None])
        self.stats = torch.vstack((counts, sums))
        return result

    def cosine(self, probes):
        # Compare every pair on identical inputs, including non-routed experts.
        outputs = torch.stack([F.normalize(self.evaluate(i, probes).float(), dim=-1)
                               for i in range(len(self.down))], dim=1)
        return (outputs @ outputs.transpose(1, 2)).mean(0)


def configure(layer):
    for name, module in list(layer.named_modules()):
        if isinstance(module, nn.Linear):
            layer.set_submodule(name, CPULinear(module))
    layer.mlp.experts = MeasuredExperts(layer.mlp.experts)
    return layer


def bounds(run, domain):
    prefix = len(tokens_quick[domain])
    middle, end = (15, 27) if DOMAINS[domain] == "long" else (122, 216)
    return {"quick": (0, prefix), "middle": (prefix, middle), "tail": (middle, end)}[run]


def batches(run):
    for domain, ids in enumerate(tokens("full")):
        begin, end = bounds(run, domain)
        width = ids.shape[1]
        for start in range(begin, end, 8192 // width):
            part = ids[start:min(start + 8192 // width, end)]
            yield domain, start, domain * ids.numel() + start * width, part


def forward(layer, ids, hidden, offset):
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding.offset = offset
    positions = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, len(ids), -1)
    rope = hf.Qwen4MoeTextRotaryEmbedding(CFG)(hidden, positions)
    mask = hf.create_compression_mask(CFG, hidden, None)
    return layer(hidden, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids)


def atomic_save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run_layer(run, directory, i):
    started = time.monotonic()
    layer = configure(decoder(i))
    experts = layer.mlp.experts
    embed = weight("embed_tokens.weight") if i == 0 else None
    stats = torch.zeros((7, 3, 256), dtype=torch.float64)
    probes = []
    seen = torch.zeros(7, dtype=torch.int64)
    rng = np.random.default_rng(CORPUS["seed"] + i)
    probe_count = 8 if run == "quick" else 12
    positions = []
    for domain, ids in enumerate(tokens("full")):
        begin, end = bounds(run, domain)
        length = (end - begin) * ids.shape[1]
        positions.append(torch.from_numpy(rng.choice(length, probe_count, replace=False)))

    def capture(module, inputs):
        x = inputs[0]
        local = positions[d] - seen[d]
        module.probes = x[local[(local >= 0) & (local < len(x))]]

    handle = experts.register_forward_pre_hook(capture)
    for b, (d, start, offset, ids) in enumerate(batches(run)):
        path = directory / f"state-{d}-{start}.pt"
        state = torch.load(path, weights_only=True, mmap=True) if path.exists() else {"layer": -1}
        if state["layer"] == i - 1:
            hidden = F.embedding(ids, embed).repeat(1, 1, CFG.hc_count) if i == 0 else state["hidden"]
            output = forward(layer, ids, hidden, offset)
            if not torch.isfinite(output).all() or not torch.isfinite(experts.stats).all():
                raise ValueError(f"Nonfinite result in layer {i}, batch {b}")
            state = dict(layer=i, stats=experts.stats, probes=experts.probes, hidden=output)
            atomic_save(path, state)
            del hidden, output
        assert state["layer"] == i
        assert state["stats"][0].sum() == ids.numel() * CFG.num_experts_per_tok
        assert abs(state["stats"][1].sum() / ids.numel() - 1) < 0.004
        stats[d] += state["stats"]
        probes.append(state["probes"].clone())
        seen[d] += ids.numel()
        del state
        print(f"{run} L{i} batch={b} {DOMAINS[d]} tokens={seen.sum().item()} elapsed={time.monotonic()-started:.2f}", flush=True)
    handle.remove()
    samples = torch.cat(probes)
    assert len(samples) == 7 * probe_count
    cosine = experts.cosine(samples)
    assert torch.isfinite(cosine).all()
    assert (cosine.diag() - 1).abs().max() < 1e-4
    result = dict(layer=i, stats=stats, tokens=seen, cosine=cosine, probes=len(samples),
                  seconds=time.monotonic() - started)
    atomic_save(directory / f"layer-{i:02}.pt", result)
    print("Completed", run, i, result["seconds"], flush=True)


tokens_quick = tokens("quick")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["quick", "middle", "tail"])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    directory = ROOT / args.run
    directory.mkdir(exist_ok=True)
    with torch.inference_mode():
        for i in range(CFG.num_hidden_layers):
            if not (directory / f"layer-{i:02}.pt").exists():
                run_layer(args.run, directory, i)
