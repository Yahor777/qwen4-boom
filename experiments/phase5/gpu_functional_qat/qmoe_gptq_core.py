"""Matrix-level QMoE GPTQ core for Phase 5.

Algorithm follows IST-DASLab/qmoe gptq.py/quant.py at commit
9110baa9466f2a7d8590e3c5dc3a5e11f7446604: full-row asymmetric ternary,
percdamp=0.1, blocksize=128, no actorder, no clipping search.
"""
import torch


def find_params_batch(x):
    tmp = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
    xmin = torch.minimum(x.min(-1).values, tmp)
    xmax = torch.maximum(x.max(-1).values, tmp)
    both_zero = (xmin == 0) & (xmax == 0)
    if torch.any(both_zero):
        xmin[both_zero] = -1
        xmax[both_zero] = 1
    return xmax.unsqueeze(-1), xmin.unsqueeze(-1)


def quantize_ternary(x, scale, zero):
    while scale.ndim < x.ndim:
        scale = scale.unsqueeze(-1)
        zero = zero.unsqueeze(-1)
    pos = x > scale / 2
    neg = x < zero / 2
    deq = pos.float() * scale + neg.float() * zero
    code = pos.to(torch.int8) - neg.to(torch.int8)
    return deq, code


def hessian_qmoe(inp):
    n = inp.shape[0]
    if n == 0:
        return torch.eye(inp.shape[-1], device=inp.device, dtype=torch.float32)
    x = inp.float().reshape((-1, inp.shape[-1]))
    h = x.T @ x
    h /= 2 / n
    return h


def batch_gptq_ternary(W, H, blocksize=128, percdamp=0.1):
    """W [B,rows,columns], H [B,columns,columns]; full-row QMoE ternary."""
    W = W.clone().float()
    B, rows, columns = W.shape
    dev = W.device
    Q = torch.zeros_like(W)
    codes = torch.zeros((B, rows, columns), device=dev, dtype=torch.int8)
    scale, zero = find_params_batch(W)
    scales = scale.squeeze(-1).clone()
    zeros = zero.squeeze(-1).clone()

    diag = torch.arange(columns, device=dev)
    H = H.clone().float()
    damp = percdamp * torch.mean(H[:, diag, diag], dim=-1, keepdim=True)
    damp = torch.maximum(damp, 1e-6 * torch.ones_like(damp))
    H[:, diag, diag] += damp

    fallbacks = 0
    while True:
        try:
            H1 = torch.linalg.cholesky(H)
            H1 = torch.cholesky_inverse(H1)
            Hinv = torch.linalg.cholesky(H1, upper=True)
            break
        except RuntimeError as ex:
            text = str(ex)
            if "Batch element " not in text:
                raise
            idx = int(text.replace("linalg.cholesky: (Batch element ", "").split("):")[0])
            H[idx] = torch.eye(columns, device=dev)
            fallbacks += 1

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, :, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        C1 = torch.zeros_like(codes[:, :, i1:i2])
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, :, i]
            d = Hinv1[:, i, i].unsqueeze(1)
            q, c = quantize_ternary(w, scales, zeros)
            Q1[:, :, i] = q
            C1[:, :, i] = c
            err1 = (w - q) / d
            W1[:, :, i:] -= err1.unsqueeze(2) * Hinv1[:, i, i:].unsqueeze(1)
            Err1[:, :, i] = err1
        Q[:, :, i1:i2] = Q1
        codes[:, :, i1:i2] = C1
        if i2 < columns:
            W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])
    if dev.type == "cuda":
        torch.cuda.synchronize(device=dev)
    return Q, codes, scales, zeros, fallbacks
