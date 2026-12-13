"""Minimal counterexamples for the historical worker code at 8e13ccd."""
import hashlib
import json

import numpy as np
import torch


def legacy_key(ids, x):
    return hashlib.sha256(ids.tobytes()[:1<<20]).hexdigest()[:16]+":"+str(len(x))


def probe():
    torch.manual_seed(42)
    a = torch.zeros(4,2,requires_grad=True)
    b = torch.zeros(2,4,requires_grad=True)
    (a @ b - 1).square().sum().backward()
    assert a.grad.norm() == b.grad.norm() == 0
    (a @ torch.randn_like(b) - 1).square().sum().backward()
    assert a.grad.norm() > 0
    ids = np.zeros((16385,8),dtype="<i8")
    x = np.ones(len(ids))
    key = legacy_key(ids,x)
    assert key == legacy_key(ids,x*2)
    ids[-1,0] = 7
    assert key == legacy_key(ids,x)
    # Equal per-document lengths survive a within-document permutation.
    tokens = np.arange(256)
    swapped = tokens.copy()
    swapped[[0,1]] = swapped[[1,0]]
    assert tokens[:255].shape == swapped[:255].shape and not np.array_equal(tokens,swapped)
    y = np.ones((2,2048))
    ratio = np.mean(np.sum(y**2,1))/np.mean(y**2)
    assert ratio == 2048
    return dict(dead_both_zero=True, repaired_A_grad_norm=a.grad.norm().item(),
                changed_X_and_last_id_collide=True, key=key, count_only_misses_swap=True,
                per_layer_factor_vs_energy_ratio=ratio)


if __name__ == "__main__":
    print(json.dumps(probe(),indent=2))
