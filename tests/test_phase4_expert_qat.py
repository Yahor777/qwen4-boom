import numpy as np
import torch

from experiments.phase4.expert_qat.qat_core import (
    AffineFakeQuant,
    NonuniformFakeQuant,
    affine_dequant_np,
    affine_ptq_params_np,
    lloyd_max_gaussian_levels,
    nonuniform_dequant_np,
    nonuniform_ptq_np,
    pack_affine_matrix,
    pack_bits,
    pack_nonuniform_matrix,
    packed_size_bytes,
    unpack_affine_matrix,
    unpack_bits,
    unpack_nonuniform_matrix,
)


def test_bitpack_roundtrip_small_widths():
    rng = np.random.default_rng(123)
    for bits in (2, 3, 4):
        x = rng.integers(0, 1 << bits, size=1027, dtype=np.uint8)
        assert np.array_equal(unpack_bits(pack_bits(x, bits), len(x), bits), x)


def test_affine_pack_roundtrip_exact_at_serialized_precision():
    rng = np.random.default_rng(124)
    w = rng.normal(size=(4, 256)).astype(np.float32)
    q, mn, scale = affine_ptq_params_np(w, 3, 128)
    packed = pack_affine_matrix(q, mn, scale, 3, 128)
    uq, umn, uscale, bits, group, shape = unpack_affine_matrix(packed.payload)
    assert np.array_equal(uq, q)
    assert np.array_equal(umn, mn.astype(np.float16).astype(np.float32))
    assert np.array_equal(uscale, scale.astype(np.float16).astype(np.float32))
    assert (bits, group, shape) == (3, 128, (4, 256))
    assert packed.total_bytes == packed_size_bytes("affine", (4, 256), 3, 128)
    assert len(packed.payload) == packed.total_bytes
    rec = affine_dequant_np(uq, umn, uscale, group)
    assert rec.shape == w.shape


def test_nonuniform_pack_roundtrip_exact_at_serialized_precision():
    rng = np.random.default_rng(125)
    w = rng.normal(size=(4, 256)).astype(np.float32)
    levels = lloyd_max_gaussian_levels(2)
    q, scale = nonuniform_ptq_np(w, levels, 2, 128)
    packed = pack_nonuniform_matrix(q, levels, scale, 2, 128)
    uq, ulevels, uscale, bits, group, shape = unpack_nonuniform_matrix(packed.payload)
    assert np.array_equal(uq, q)
    assert np.array_equal(ulevels, levels.astype(np.float16).astype(np.float32))
    assert np.array_equal(uscale, scale.astype(np.float16).astype(np.float32))
    assert (bits, group, shape) == (2, 128, (4, 256))
    assert packed.total_bytes == packed_size_bytes("nonuniform", (4, 256), 2, 128)
    rec = nonuniform_dequant_np(uq, ulevels, uscale, group)
    assert rec.shape == w.shape


def test_affine_fake_quant_output_is_finite_and_hard_state_packable():
    torch.manual_seed(126)
    w = torch.randn(4, 256) * 0.02
    module = AffineFakeQuant(w, 3, 128)
    y = module()
    assert y.shape == w.shape
    assert torch.isfinite(y).all()
    q, mn, scale = module.hard_state()
    packed = pack_affine_matrix(q, mn, scale, 3, 128)
    assert len(packed.payload) == packed.total_bytes


def test_nonuniform_fake_quant_trains_levels_and_scales():
    torch.manual_seed(127)
    w = torch.randn(4, 256) * 0.02
    module = NonuniformFakeQuant(w, 2, 128)
    loss = (module() - w).square().mean()
    loss.backward()
    assert module.levels.grad is not None
    assert module.log_scale.grad is not None
    assert torch.isfinite(module.levels.grad).all()
    assert torch.isfinite(module.log_scale.grad).all()
    assert module.levels.grad.abs().sum() > 0
    assert module.log_scale.grad.abs().sum() > 0


def test_packed_size_increases_with_bits_and_group_metadata():
    shape = (16, 256)
    assert packed_size_bytes("affine", shape, 4, 128) > packed_size_bytes("affine", shape, 3, 128)
    assert packed_size_bytes("affine", shape, 3, 64) > packed_size_bytes("affine", shape, 3, 256)
    assert packed_size_bytes("nonuniform", shape, 4, 128) > packed_size_bytes("nonuniform", shape, 2, 128)
