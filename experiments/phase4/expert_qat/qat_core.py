"""Core quantization, packing, and small expert QAT primitives for Phase 4.

These are research prototypes.  The packed formats are explicit custom byte
layouts, not native GGUF types.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

QuantKind = Literal["affine", "nonuniform"]


def lloyd_max_gaussian_levels(bits: int, iterations: int = 100) -> np.ndarray:
    """Symmetric zero-mean unit-Gaussian Lloyd-Max reconstruction levels."""
    n = 1 << bits
    # Deterministic initial reconstruction points spread over the useful Gaussian range.
    x = np.linspace(-3.5, 3.5, 4097, dtype=np.float64)
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    cdf = np.concatenate(([0.0], np.cumsum((pdf[:-1] + pdf[1:]) * 0.5 * (x[1] - x[0]))))
    cdf /= cdf[-1]
    qs = (np.arange(n, dtype=np.float64) + 0.5) / n
    levels = np.interp(qs, cdf, x)
    # Force exact symmetry before iterating; the iteration remains symmetric because the density is.
    levels = (levels - levels[::-1]) * 0.5
    for _ in range(iterations):
        boundaries = (levels[:-1] + levels[1:]) * 0.5
        edges = np.concatenate(([-np.inf], boundaries, [np.inf]))
        new = np.empty_like(levels)
        for i in range(n):
            lo, hi = edges[i], edges[i + 1]
            sel = (x >= lo) & (x <= hi)
            mass = np.trapezoid(pdf[sel], x[sel])
            if mass <= 0:
                new[i] = levels[i]
            else:
                new[i] = np.trapezoid(x[sel] * pdf[sel], x[sel]) / mass
        new = (new - new[::-1]) * 0.5
        if np.max(np.abs(new - levels)) < 1e-12:
            levels = new
            break
        levels = new
    return levels.astype(np.float32)


def reshape_groups(w: torch.Tensor, group: int) -> torch.Tensor:
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"width {cols} is not divisible by group {group}")
    return w.reshape(rows, cols // group, group)


def affine_ptq_params_np(w: np.ndarray, bits: int, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"width {cols} is not divisible by group {group}")
    x = w.reshape(rows, cols // group, group).astype(np.float32, copy=False)
    mn = x.min(axis=2)
    mx = x.max(axis=2)
    maxq = float((1 << bits) - 1)
    scale = np.maximum((mx - mn) / maxq, 1e-12).astype(np.float32)
    q = np.rint((x - mn[:, :, None]) / scale[:, :, None]).clip(0, maxq).astype(np.uint8)
    return q.reshape(rows, cols), mn.astype(np.float32), scale


def affine_dequant_np(q: np.ndarray, mn: np.ndarray, scale: np.ndarray, group: int) -> np.ndarray:
    rows, cols = q.shape
    z = q.reshape(rows, cols // group, group).astype(np.float32)
    return (z * scale[:, :, None] + mn[:, :, None]).reshape(rows, cols)


def nonuniform_ptq_np(w: np.ndarray, levels: np.ndarray, bits: int, group: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = w.shape
    x = w.reshape(rows, cols // group, group).astype(np.float32, copy=False)
    lv = np.asarray(levels, dtype=np.float32)
    # Use a robust group scale so the outermost Lloyd levels cover the row-group range.
    maxabs = np.maximum(np.abs(x).max(axis=2), 1e-12)
    scale = (maxabs / max(float(np.max(np.abs(lv))), 1e-12)).astype(np.float32)
    z = x / scale[:, :, None]
    d = np.abs(z[:, :, :, None] - lv[None, None, None, :])
    q = np.argmin(d, axis=3).astype(np.uint8)
    return q.reshape(rows, cols), scale


def nonuniform_dequant_np(q: np.ndarray, levels: np.ndarray, scale: np.ndarray, group: int) -> np.ndarray:
    rows, cols = q.shape
    z = np.asarray(levels, dtype=np.float32)[q.reshape(rows, cols // group, group)]
    return (z * scale[:, :, None]).reshape(rows, cols)


def pack_bits(q: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integer indices little-endian/bit-plane order independent of row padding."""
    flat = np.ascontiguousarray(q.reshape(-1), dtype=np.uint8)
    if flat.size == 0:
        return b""
    if int(flat.max(initial=0)) >= (1 << bits):
        raise ValueError("index does not fit bit width")
    pos = np.arange(flat.size, dtype=np.uint64) * bits
    out = np.zeros((flat.size * bits + 7) // 8, dtype=np.uint8)
    for bit in range(bits):
        bitpos = pos + bit
        byte_idx = (bitpos // 8).astype(np.int64)
        bit_idx = (bitpos % 8).astype(np.uint8)
        part = ((flat >> bit) & 1).astype(np.uint8) << bit_idx
        np.bitwise_or.at(out, byte_idx, part)
    return out.tobytes()


def unpack_bits(data: bytes, count: int, bits: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    if len(raw) != (count * bits + 7) // 8:
        raise ValueError(f"packed length {len(raw)} does not match count/bits")
    pos = np.arange(count, dtype=np.uint64) * bits
    out = np.zeros(count, dtype=np.uint8)
    for bit in range(bits):
        bitpos = pos + bit
        byte_idx = (bitpos // 8).astype(np.int64)
        bit_idx = (bitpos % 8).astype(np.uint8)
        out |= ((raw[byte_idx] >> bit_idx) & 1).astype(np.uint8) << bit
    return out


@dataclass(frozen=True)
class PackedMatrix:
    payload: bytes
    format_name: str
    kind: QuantKind
    bits: int
    group: int
    shape: tuple[int, int]
    metadata_bytes: int
    index_bytes: int
    parameter_bytes: int
    padding_bytes: int
    total_bytes: int


def _pad64_len(n: int) -> int:
    return (-n) % 64


def pack_affine_matrix(q: np.ndarray, mn: np.ndarray, scale: np.ndarray, bits: int, group: int) -> PackedMatrix:
    rows, cols = q.shape
    groups = cols // group
    header = bytearray(64)
    header[:8] = b"QATAFF1\0"
    struct.pack_into("<IIIHH", header, 8, bits, group, rows, groups, 0)
    params = mn.astype("<f2").tobytes() + scale.astype("<f2").tobytes()
    indices = pack_bits(q, bits)
    unpadded = 64 + len(params) + len(indices)
    padding = _pad64_len(unpadded)
    payload = bytes(header) + params + indices + b"\0" * padding
    return PackedMatrix(payload, "QATAFF1", "affine", bits, group, (rows, cols), 64, len(indices), len(params), padding, len(payload))


def unpack_affine_matrix(payload: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, tuple[int, int]]:
    if len(payload) < 64 or payload[:8] != b"QATAFF1\0":
        raise ValueError("not a QATAFF1 payload")
    bits, group, rows, groups, _ = struct.unpack_from("<IIIHH", payload, 8)
    cols = groups * group
    count = rows * cols
    nparams = rows * groups
    off = 64
    mn = np.frombuffer(payload[off:off + 2 * nparams], dtype="<f2").astype(np.float32).reshape(rows, groups)
    off += 2 * nparams
    scale = np.frombuffer(payload[off:off + 2 * nparams], dtype="<f2").astype(np.float32).reshape(rows, groups)
    off += 2 * nparams
    nidx = (count * bits + 7) // 8
    q = unpack_bits(payload[off:off + nidx], count, bits).reshape(rows, cols)
    return q, mn, scale, bits, group, (rows, cols)


def pack_nonuniform_matrix(q: np.ndarray, levels: np.ndarray, scale: np.ndarray, bits: int, group: int) -> PackedMatrix:
    rows, cols = q.shape
    groups = cols // group
    header = bytearray(64)
    header[:8] = b"QATNUQ1\0"
    struct.pack_into("<IIIHH", header, 8, bits, group, rows, groups, len(levels))
    params = np.asarray(levels, dtype=np.float16).tobytes() + scale.astype("<f2").tobytes()
    indices = pack_bits(q, bits)
    unpadded = 64 + len(params) + len(indices)
    padding = _pad64_len(unpadded)
    payload = bytes(header) + params + indices + b"\0" * padding
    return PackedMatrix(payload, "QATNUQ1", "nonuniform", bits, group, (rows, cols), 64, len(indices), len(params), padding, len(payload))


def unpack_nonuniform_matrix(payload: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, tuple[int, int]]:
    if len(payload) < 64 or payload[:8] != b"QATNUQ1\0":
        raise ValueError("not a QATNUQ1 payload")
    bits, group, rows, groups, nlevels = struct.unpack_from("<IIIHH", payload, 8)
    cols = groups * group
    count = rows * cols
    off = 64
    levels = np.frombuffer(payload[off:off + 2 * nlevels], dtype="<f2").astype(np.float32)
    off += 2 * nlevels
    nparams = rows * groups
    scale = np.frombuffer(payload[off:off + 2 * nparams], dtype="<f2").astype(np.float32).reshape(rows, groups)
    off += 2 * nparams
    nidx = (count * bits + 7) // 8
    q = unpack_bits(payload[off:off + nidx], count, bits).reshape(rows, cols)
    return q, levels, scale, bits, group, (rows, cols)


class AffineFakeQuant(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, bits: int, group: int, train_weight: bool = True, train_params: bool = True):
        super().__init__()
        self.bits = bits
        self.group = group
        self.maxq = float((1 << bits) - 1)
        self.weight = torch.nn.Parameter(weight.detach().clone().float(), requires_grad=train_weight)
        q, mn, scale = affine_ptq_params_np(weight.detach().cpu().numpy(), bits, group)
        del q
        min0 = torch.tensor(mn, dtype=torch.float32)
        scale0 = torch.tensor(scale, dtype=torch.float32).clamp_min(1e-12)
        self.register_buffer("min0", min0)
        self.register_buffer("scale0", scale0)
        # Dimensionless parameterization keeps Adam's first step small relative to
        # each group's weight range instead of jumping by an absolute activation-size amount.
        self.min_delta = torch.nn.Parameter(torch.zeros_like(min0), requires_grad=train_params)
        self.log_scale_delta = torch.nn.Parameter(torch.zeros_like(scale0), requires_grad=train_params)

    def _grouped(self):
        return reshape_groups(self.weight, self.group)

    def forward(self) -> torch.Tensor:
        rows, cols = self.weight.shape
        x = self._grouped()
        scale = (self.scale0 * torch.exp(self.log_scale_delta)).clamp_min(1e-12)[:, :, None]
        mn = (self.min0 + self.min_delta * self.scale0)[:, :, None]
        z = (x - mn) / scale
        zc = torch.clamp(z, 0.0, self.maxq)
        qr = torch.round(zc)
        qste = zc + (qr - zc).detach()
        return (qste * scale + mn).reshape(rows, cols)

    @torch.no_grad()
    def hard_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows, cols = self.weight.shape
        x = reshape_groups(self.weight, self.group)
        scale = (self.scale0 * torch.exp(self.log_scale_delta)).clamp_min(1e-12)[:, :, None]
        mn = (self.min0 + self.min_delta * self.scale0)[:, :, None]
        q = torch.round(torch.clamp((x - mn) / scale, 0.0, self.maxq)).to(torch.uint8)
        return (
            q.reshape(rows, cols).cpu().numpy(),
            (self.min0 + self.min_delta * self.scale0).cpu().numpy(),
            (self.scale0 * torch.exp(self.log_scale_delta)).cpu().numpy(),
        )


class _NonuniformQuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, levels: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        scale_exp = scale[:, :, None]
        z = x / scale_exp
        d = (z[:, :, :, None] - levels[None, None, None, :]).abs()
        idx = torch.argmin(d, dim=3)
        out = levels[idx] * scale_exp
        ctx.save_for_backward(idx, levels, scale)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        idx, levels, scale = ctx.saved_tensors
        scale_exp = scale[:, :, None]
        # Treat assignments as locally fixed. This is the exact derivative of
        # scale*levels[idx] away from assignment boundaries, plus identity STE for x.
        grad_x = grad_out
        grad_scale = (grad_out * levels[idx]).sum(dim=2)
        contrib = (grad_out * scale_exp).reshape(-1)
        grad_levels = torch.zeros_like(levels).reshape(-1)
        grad_levels.index_add_(0, idx.reshape(-1), contrib)
        return grad_x, grad_levels.reshape_as(levels), grad_scale


class NonuniformFakeQuant(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, bits: int, group: int, train_weight: bool = True, train_params: bool = True):
        super().__init__()
        self.bits = bits
        self.group = group
        self.weight = torch.nn.Parameter(weight.detach().clone().float(), requires_grad=train_weight)
        levels0 = lloyd_max_gaussian_levels(bits)
        q, scale = nonuniform_ptq_np(weight.detach().cpu().numpy(), levels0, bits, group)
        del q
        self.levels = torch.nn.Parameter(torch.tensor(levels0, dtype=torch.float32), requires_grad=train_params)
        self.log_scale = torch.nn.Parameter(torch.log(torch.tensor(scale, dtype=torch.float32).clamp_min(1e-8)), requires_grad=train_params)

    def forward(self) -> torch.Tensor:
        rows, cols = self.weight.shape
        x = reshape_groups(self.weight, self.group)
        scale = torch.exp(self.log_scale).clamp_min(1e-12)[:, :, None]
        z = x / scale
        d = (z[:, :, :, None] - self.levels[None, None, None, :]).abs()
        del d
        scale2 = scale[:, :, 0]
        return _NonuniformQuantizeSTE.apply(x, self.levels, scale2).reshape(rows, cols)

    @torch.no_grad()
    def hard_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows, cols = self.weight.shape
        x = reshape_groups(self.weight, self.group)
        scale = torch.exp(self.log_scale).clamp_min(1e-12)[:, :, None]
        z = x / scale
        d = (z[:, :, :, None] - self.levels[None, None, None, :]).abs()
        idx = torch.argmin(d, dim=3).to(torch.uint8)
        return idx.reshape(rows, cols).cpu().numpy(), self.levels.detach().cpu().numpy(), torch.exp(self.log_scale).detach().cpu().numpy()


def swiglu_expert_forward(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    gu = x @ gate_up.T
    width = gu.shape[-1] // 2
    gate, up = gu[..., :width], gu[..., width:]
    hidden = torch.nn.functional.silu(gate) * up
    return hidden @ down.T


def normalized_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2) / torch.mean(target ** 2).clamp_min(1e-20)


def make_quant_module(kind: QuantKind, weight: torch.Tensor, bits: int, group: int, train_weight: bool = True, train_params: bool = True) -> torch.nn.Module:
    if kind == "affine":
        return AffineFakeQuant(weight, bits, group, train_weight, train_params)
    if kind == "nonuniform":
        return NonuniformFakeQuant(weight, bits, group, train_weight, train_params)
    raise ValueError(kind)


def hard_dequantized_weight(module: torch.nn.Module) -> torch.Tensor:
    if isinstance(module, AffineFakeQuant):
        q, mn, scale = module.hard_state()
        return torch.tensor(affine_dequant_np(q, mn, scale, module.group), dtype=torch.float32)
    if isinstance(module, NonuniformFakeQuant):
        q, levels, scale = module.hard_state()
        return torch.tensor(nonuniform_dequant_np(q, levels, scale, module.group), dtype=torch.float32)
    raise TypeError(type(module))


def packed_size_bytes(kind: QuantKind, shape: tuple[int, int], bits: int, group: int) -> int:
    rows, cols = shape
    groups = cols // group
    nidx = (rows * cols * bits + 7) // 8
    if kind == "affine":
        nparams = rows * groups * 2 * 2  # fp16 min + fp16 scale
    else:
        nparams = (1 << bits) * 2 + rows * groups * 2
    return 64 + nparams + nidx + _pad64_len(64 + nparams + nidx)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()
