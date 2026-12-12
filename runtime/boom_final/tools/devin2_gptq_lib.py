#!/usr/bin/env python3
"""GPTQ-style error-compensated rounding with uniform affine per-row grids.
Reference implementation for devin2 pilot; exact byte accounting:
  bits per weight + per-row fp16 scale (2B) + per-row fp16 zero-point as int offset stored as fp16 (2B).
"""
import torch

def quantize_gptq(W, H, bits, damp=0.01, order=None):
    """W [nr,nc] float32, H [nc,nc] input covariance (sum over rows), bits int.
    Returns dequantized Wq [nr,nc], packed_bits estimate in bytes.
    Cholesky-based GPTQ: process columns, quantize, propagate error via Hinv upper-triangular factor.
    """
    nr, nc = W.shape
    H = H.clone()
    diag_mean = torch.diagonal(H).mean().clamp_min(1e-12)
    U = None
    for mult in [1, 10, 100, 1000]:
        try:
            Hd = H + torch.eye(nc) * (damp * mult * diag_mean + 1e-6 * diag_mean)
            Hinv = torch.linalg.inv(Hd)
            U = torch.linalg.cholesky(Hinv, upper=True)
            break
        except Exception:
            continue
    if U is None:
        raise RuntimeError('cholesky failed at all damping levels')
    Wq = torch.zeros_like(W)
    # quantization grid params per row: use min/max of W row
    wmin = W.min(dim=1).values
    wmax = W.max(dim=1).values
    levels = 2**bits
    scale = ((wmax - wmin) / (levels - 1)).clamp_min(1e-8)
    zero = torch.round(-wmin / scale).clamp(0, levels - 1)
    def quant_vec(v, s, z):
        q = torch.round(v / s + z).clamp(0, levels - 1)
        return (q - z) * s
    err = torch.zeros_like(W)
    for c in range(nc):
        w = W[:, c] + err[:, c]
        wq = quant_vec(w, scale, zero)
        Wq[:, c] = wq
        d = (w - wq) / U[c, c].clamp_min(1e-12)
        if c + 1 < nc:
            err[:, c+1:] -= d.unsqueeze(1) * U[c, c+1:].unsqueeze(0)
    # bytes: bits/8 per weight + 4B per row (fp16 scale+zero)
    nbytes = nr * nc * bits / 8 + nr * 4
    return Wq, nbytes

def quantize_independent(W, bits):
    """same grid, plain round-to-nearest per weight (control)"""
    nr, nc = W.shape
    wmin = W.min(dim=1).values
    wmax = W.max(dim=1).values
    levels = 2**bits
    scale = ((wmax - wmin) / (levels - 1)).clamp_min(1e-8)
    zero = torch.round(-wmin / scale).clamp(0, levels - 1)
    q = torch.round(W / scale.unsqueeze(1) + zero.unsqueeze(1)).clamp(0, levels - 1)
    Wq = (q - zero.unsqueeze(1)) * scale.unsqueeze(1)
    nbytes = nr * nc * bits / 8 + nr * 4
    return Wq, nbytes
