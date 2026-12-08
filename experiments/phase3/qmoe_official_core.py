"""Faithful matrix-level copy of the public QMoE batch GPTQ core, extended to expose integer codes.

Original QMoE code copyright (C) QMoE.2023 Elias Frantar, Apache License 2.0.
Source: https://github.com/IST-DASLab/qmoe (gptq.py and quant.py).
The algorithmic core follows the public implementation. It is not an end-to-end
QMoE implementation for Qwen; model-specific data extraction and storage are external.
"""

import torch

def find_params_batch(x, bits):
    # x [B,R,C]; returns scale/zero [B,R,1], following qmoe/quant.py with sym=False.
    tmp = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
    xmin = torch.minimum(x.min(-1).values, tmp)
    xmax = torch.maximum(x.max(-1).values, tmp)
    both_zero = (xmin == 0) & (xmax == 0)
    if torch.any(both_zero):
        xmin[both_zero] = -1
        xmax[both_zero] = 1
    if bits == 'ternary':
        scale = xmax
        zero = xmin
    else:
        maxq = 3 if bits == '2bit' else 2 ** int(bits) - 1
        scale = (xmax - xmin) / maxq
        zero = torch.round(-xmin / scale)
    return scale.unsqueeze(-1), zero.unsqueeze(-1)

def quantize_official(x, scale, zero, bits):
    # x [B,R], scale/zero [B,R] or [B,R,1]; returns dequantized values and integer codes.
    while scale.ndim > x.ndim:
        scale = scale.squeeze(-1)
        zero = zero.squeeze(-1)
    while scale.ndim < x.ndim:
        scale = scale.unsqueeze(-1)
        zero = zero.unsqueeze(-1)
    if bits == 'ternary':
        pos = x > scale / 2
        neg = x < zero / 2
        deq = pos.float() * scale + neg.float() * zero
        code = pos.to(torch.int8) - neg.to(torch.int8)
        return deq, code
    maxq = 3 if bits == '2bit' else 2 ** int(bits) - 1
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero), q.to(torch.uint8)

def batch_gptq_qmoe(W, H, bits, blocksize=128, percdamp=.1, groupsize=-1):
    """Batched GPTQ using the public QMoE algorithm.

    W [B,rows,columns], H [B,columns,columns]. Returns dequantized weights,
    integer codes, scales and zeros. No actorder, matching the default public command.
    """
    dtype = W.dtype
    W = W.clone().float()
    B, rows, columns = W.shape
    dev = W.device
    Q = torch.zeros_like(W)
    codes = torch.zeros((B, rows, columns), device=dev, dtype=torch.int8 if bits == 'ternary' else torch.uint8)
    ngroups = columns // groupsize if groupsize != -1 else 1
    scales = torch.zeros((B, rows, ngroups), device=dev, dtype=torch.float32)
    zeros = torch.zeros_like(scales)

    diag = torch.arange(columns, device=dev)
    H = H.clone().float()
    damp = percdamp * torch.mean(H[:, diag, diag], axis=-1, keepdim=True)
    damp = torch.maximum(damp, 1e-6 * torch.ones_like(damp))
    H[:, diag, diag] += damp

    # Retry singular batch elements with identity Hessians, as the public implementation does.
    while True:
        try:
            H1 = torch.linalg.cholesky(H)
            H1 = torch.cholesky_inverse(H1)
            Hinv = torch.linalg.cholesky(H1, upper=True)
            break
        except RuntimeError as ex:
            text = str(ex)
            if 'Batch element ' not in text:
                raise
            idx = int(text.replace('linalg.cholesky: (Batch element ', '').split('):')[0])
            H[idx] = torch.eye(columns, device=dev)

    if groupsize == -1:
        scale, zero = find_params_batch(W, bits)
        scales[:, :, 0] = scale.squeeze(-1)
        zeros[:, :, 0] = zero.squeeze(-1)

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
            col = i1 + i
            if groupsize != -1 and col % groupsize == 0:
                scale, zero = find_params_batch(W[:, :, col:col + groupsize], bits)
                gi = col // groupsize
                scales[:, :, gi] = scale.squeeze(-1)
                zeros[:, :, gi] = zero.squeeze(-1)
            gi = col // groupsize if groupsize != -1 else 0
            q, c = quantize_official(w, scales[:, :, gi], zeros[:, :, gi], bits)
            Q1[:, :, i] = q
            C1[:, :, i] = c
            err1 = (w - q) / d
            W1[:, :, i:] -= err1.unsqueeze(2) * Hinv1[:, i, i:].unsqueeze(1)
            Err1[:, :, i] = err1

        Q[:, :, i1:i2] = Q1
        codes[:, :, i1:i2] = C1
        W[:, :, i2:] -= torch.matmul(Err1, Hinv[:, i1:i2, i2:])

    torch.cuda.synchronize(device=dev)
    return Q.to(dtype), codes, scales, zeros

def rtn_qmoe(W, bits, groupsize):
    W = W.float()
    B, rows, columns = W.shape
    ng = columns // groupsize
    Q = torch.empty_like(W)
    codes = torch.empty((B, rows, columns), device=W.device, dtype=torch.int8 if bits == 'ternary' else torch.uint8)
    scales = torch.empty((B, rows, ng), device=W.device)
    zeros = torch.empty_like(scales)
    for gi in range(ng):
        sl = slice(gi * groupsize, (gi + 1) * groupsize)
        scale, zero = find_params_batch(W[:, :, sl], bits)
        q, c = quantize_official(W[:, :, sl], scale.squeeze(-1), zero.squeeze(-1), bits)
        Q[:, :, sl] = q
        codes[:, :, sl] = c
        scales[:, :, gi] = scale.squeeze(-1)
        zeros[:, :, gi] = zero.squeeze(-1)
    return Q, codes, scales, zeros
