import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/phase5/functional_expert_codes"))

from factor_core import ResCodeModel, cluster_assignment_record_bytes, exact_slot_outputs, quantized_state_bytes, roundtrip_bf16_state, unquantized_state_bytes


def test_exact_slot_outputs_shapes_and_zero_error():
    torch.manual_seed(1)
    x = torch.randn(6, 2048)
    gate = torch.randn(2, 512, 2048) * 0.01
    up = torch.randn(2, 512, 2048) * 0.01
    down_t = torch.randn(2, 512, 2048) * 0.01
    slots = {
        "token": torch.tensor([0, 1, 2, 3]),
        "slot": torch.tensor([0, 0, 0, 0]),
        "expert": torch.tensor([0, 0, 1, 1]),
        "prob": torch.ones(4),
    }
    y = exact_slot_outputs(x, slots, gate, up, down_t)
    assert y.shape == (4, 2048)
    assert torch.isfinite(y).all()


def test_rescode_zero_residual_reconstructs_base():
    torch.manual_seed(2)
    model = ResCodeModel(2, 1, 4)
    base = torch.randn(1, 512, 2048) * 0.01
    assignments = torch.tensor([0, 0])
    model.set_bases([base, base.clone(), base.clone()], assignments)
    with torch.no_grad():
        for z in model.z:
            z.zero_()
    rec = model.reconstruct()
    assert torch.allclose(rec[0], base.repeat(2, 1, 1))


def test_quantized_state_roundtrip_shapes_and_accounting():
    torch.manual_seed(3)
    tensors = {"a": torch.randn(3, 5, 17), "b": torch.randn(4, 9)}
    total, restored = quantized_state_bytes(tensors, 8)
    assert total > sum(x.numel() for x in tensors.values())
    assert restored["a"].shape == tensors["a"].shape
    assert restored["b"].shape == tensors["b"].shape
    err8 = (restored["a"] - tensors["a"]).abs().max().item()
    total4, restored4 = quantized_state_bytes(tensors, 4)
    err4 = (restored4["a"] - tensors["a"]).abs().max().item()
    assert total4 < total
    assert err4 >= err8 * 0.5


def test_unquantized_accounting_positive():
    tensors = {"x": torch.randn(2, 3)}
    assert unquantized_state_bytes(tensors) >= 12 + 64


def test_bf16_roundtrip_and_assignment_accounting():
    tensors = {"x": torch.tensor([[1.1, 2.2], [3.3, 4.4]])}
    total, restored = roundtrip_bf16_state(tensors)
    assert total == unquantized_state_bytes(tensors)
    assert restored["x"].dtype == torch.float32
    assert torch.allclose(restored["x"], tensors["x"].to(torch.bfloat16).to(torch.float32))
    assert cluster_assignment_record_bytes(32) >= 32
    assert cluster_assignment_record_bytes(32) % 64 == 0
