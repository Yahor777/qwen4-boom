"""Differentiable Qwen4 REAP96 decoder for fresh 256-token text windows."""
import math

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from distill import Tail, gpu
from prune_gguf import OUT, ROOT

BASE = OUT / "reap96-Q8_0-00001-of-00002.gguf"
DATA = ROOT / "A/blocks96"
Q = gguf.GGMLQuantizationType


def unpack(tensor):
    if tensor.tensor_type != Q.Q8_0:
        if tensor.tensor_type not in (Q.F32, Q.F16):
            raise ValueError(tensor.name)
        return gpu(tensor.data).float()
    # Q8_0 stores an fp16 multiplier followed by 32 signed integers.
    return decode_q8(gpu(tensor.data))


def decode_q8(data):
    blocks = data.view(-1, 34)
    scales = blocks[:, :2].view(torch.float16)
    values = blocks[:, 2:].view(torch.int8).half() * scales
    return values.view(*data.shape[:-1], data.shape[-1] // 34 * 32)


def causal_convolution(x, weight, dilation=1):
    kernel = weight.shape[-1]
    padded = F.pad(x, (0, 0, (kernel - 1) * dilation, 0))
    return sum(padded[i * dilation:i * dilation + len(x)] * weight[:, i] for i in range(kernel))


def rotary(x):
    # All four IMRoPE position channels coincide on text.
    freq = 1e7 ** (-torch.arange(32, device=x.device) / 32)
    theta = torch.arange(len(x), device=x.device)[:, None, None] * freq
    a, b, tail = x.split([32, 32, 192], -1)
    return torch.cat((a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin(), tail), -1)


def delta_rule(q, k, v, decay, beta):
    # For a zero initial state solve all delta updates simultaneously.
    # u_t = beta_t * (v_t - sum_{s<t} D_ts (k_t.k_s) u_s)
    log_decay = decay.T.cumsum(1)
    factors = (log_decay.unsqueeze(2) - log_decay.unsqueeze(1)).tril().exp().tril()
    beta = beta.T.unsqueeze(2)
    coupling = ((k @ k.mT) * factors * beta).tril(-1)
    updates = torch.linalg.solve_triangular(coupling, beta * v, upper=False, unitriangular=True)
    return ((q @ k.mT) * factors) @ updates / math.sqrt(128)


class Block(Tail):
    def __init__(self, tensors, layer, rank=16, *, adapt_up=False):
        nn.Module.__init__(self)
        self.layer = layer
        prefix = f"blk.{layer}."
        self.weights = {}
        for name, tensor in tensors.items():
            if name.startswith(prefix) and ".indexer." not in name:
                key = name[len(prefix):].removesuffix(".weight").removesuffix(".bias")
                self.weights[key] = unpack(tensor)
        self.projection = "attn_output" if layer % 4 == 3 else "ssm_out"
        self.tuned = nn.ParameterDict({
            key: nn.Parameter(w.float().clone()) for key, w in self.weights.items()
            if key == "ffn_gate_inp" or key.endswith("_norm")
        })
        self.left = nn.ParameterDict()
        self.right = nn.ParameterDict()
        projections = [self.projection, "ffn_down_exps"]
        if adapt_up:
            projections.append("ffn_up_exps")
        for name in projections:
            *batch, rows, cols = self.weights[name].shape
            self.left[name] = nn.Parameter(torch.zeros(*batch, rows, rank, device="cuda"))
            self.right[name] = nn.Parameter(torch.randn(*batch, rank, cols, device="cuda") / math.sqrt(cols))

    def project(self, x, name):
        w = self.weights[name]
        y = F.linear(x.to(w.dtype), w).float()
        if name in self.left:
            y = y + F.linear(F.linear(x.float(), self.right[name]), self.left[name])
        return y

    def ple(self, hidden, emb):
        def norm(x, key):
            return F.rms_norm(x.view_as(hidden), (2048,), eps=1e-6) * self.weights[key].view(4, 2048)

        key = norm(self.project(emb, "ple_key"), "ple_norm_key")
        query = norm(hidden, "ple_norm_query")
        score = (key * query).sum(-1, keepdim=True) / math.sqrt(2048)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        gated = self.project(emb, "ple_value").unsqueeze(1) * gate
        x = norm(gated, "ple_norm_conv").flatten(1)
        conv = causal_convolution(x, self.weights["ple_conv1d"], dilation=3)
        return hidden + gated + F.silu(conv).view_as(hidden)

    def attention(self, x):
        # 256 positions fit below the indexer's top-k, so the mask is causal.
        q, gate = self.project(x, "attn_q").view(len(x), 16, 512).chunk(2, dim=-1)
        k = self.project(x, "attn_k").view(len(x), 2, 256)
        v = self.project(x, "attn_v").view(len(x), 2, 256)
        q = rotary(F.rms_norm(q, (256,), self.tuned["attn_q_norm"], eps=1e-6))
        k = rotary(F.rms_norm(k, (256,), self.tuned["attn_k_norm"], eps=1e-6))
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(8, 0),
            v.transpose(0, 1).repeat_interleave(8, 0), is_causal=True)
        return (out.transpose(0, 1) * gate.sigmoid()).flatten(1)

    def linear_attention(self, x):
        qkv, z = self.project(x, "attn_qkv_gate").split([8192, 4096], -1)
        beta, alpha = self.project(x, "ssm_beta_alpha").chunk(2, dim=-1)
        decay = F.softplus(alpha + self.weights["ssm_dt"]) * self.weights["ssm_a"]
        data = F.silu(causal_convolution(qkv, self.weights["ssm_conv1d"]))
        q, k, v = data.view(len(x), 64, 128).transpose(0, 1).split([16, 16, 32])
        q = F.normalize(q, dim=-1, eps=1e-6).repeat(2, 1, 1)
        k = F.normalize(k, dim=-1, eps=1e-6).repeat(2, 1, 1)
        y = delta_rule(q, k, v, decay, beta.sigmoid()).transpose(0, 1)
        return F.rms_norm(y, (128,), self.tuned["ssm_norm"], eps=1e-6).flatten(1) * z.sigmoid()

    def routed(self, x):
        logits, ids = F.linear(x, self.tuned["ffn_gate_inp"]).topk(8)
        experts = self.tuned["ffn_gate_inp"].shape[0]
        # Pack selected rows into a padded batch so each expert is loaded once.
        selected, order = ids.flatten().sort()
        counts = torch.bincount(selected, minlength=experts)
        stride = (int(counts.max()) + 7) // 8 * 8
        starts = counts.cumsum(0) - counts
        slots = selected * stride + torch.arange(len(order), device=x.device) - starts[selected]
        gather = torch.empty_like(slots).scatter_(0, order, slots)
        packed = x.new_zeros((experts * stride, 2048), dtype=torch.float16)
        packed[slots] = x[order // 8].half()
        inputs = packed.view(experts, stride, 2048)
        gate = inputs @ self.weights["ffn_gate_exps"].mT
        up = inputs @ self.weights["ffn_up_exps"].mT
        if "ffn_up_exps" in self.left:
            low = inputs.float() @ self.right["ffn_up_exps"].mT
            up = up + (low @ self.left["ffn_up_exps"].mT).half()
        inner = F.silu(gate) * up
        key = "ffn_down_exps"
        result = inner @ self.weights[key].mT
        delta = (inner.float() @ self.right[key].mT) @ self.left[key].mT
        outputs = (result.float() + delta).view(-1, 2048)[gather].view(len(x), 8, 2048)
        return (outputs * logits.softmax(1).unsqueeze(-1)).sum(1)

    def forward(self, hidden, ple, debug=None):
        if self.layer == 1:
            hidden = self.ple(hidden, ple)
        x, inject = self.mix(hidden, "hc_attn")
        gated = self.attention(x) if self.projection == "attn_output" else self.linear_attention(x)
        mid = hidden + inject * self.project(gated, self.projection).unsqueeze(1)
        if debug is not None:
            debug.update(attn=gated, mid=mid)
        x, inject = self.mix(mid, "hc_ffn")
        shared = F.silu(self.project(x, "ffn_gate_shexp")) * self.project(x, "ffn_up_shexp")
        shared = self.project(shared, "ffn_down_shexp") * self.project(x, "ffn_gate_inp_shexp").sigmoid()[:, None]
        return mid + inject * (shared + self.routed(x)).unsqueeze(1)


@torch.no_grad()
def check():
    tensors = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    with np.load(DATA / "student.npz") as sample:
        for layer in range(40):
            block = Block(tensors, layer)
            hidden = gpu(sample[f"h{layer}"]).float()
            debug = {}
            output = block(hidden, gpu(sample["ple"]), debug)
            target = gpu(sample[f"h{layer + 1}"]).float()
            scores = [F.cosine_similarity(x.flatten(1), gpu(sample[f"{key}{layer}"]).float().flatten(1)).mean()
                      for key, x in debug.items()]
            scores.append(F.cosine_similarity((output-hidden).flatten(1), (target-hidden).flatten(1)).mean())
            print(layer, *(s.item() for s in scores), flush=True)
            if not min(s.item() for s in scores) > 0.98:
                raise ValueError(f"Reconstruction failed at {layer}")
            del block


if __name__ == "__main__":
    check()
