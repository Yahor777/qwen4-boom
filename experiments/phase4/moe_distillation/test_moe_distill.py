#!/usr/bin/env python3
"""Small deterministic tests for distillation primitives; not quality evidence."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from moe_distill import ReducedMoeStudent, conditional_teacher_probs, experts_forward_positions, router_kl, router_probs
from qwen4_range import HfRangeReader, TensorMeta, bf16_bytes_to_float32
from run_layer0_distillation import leakage_audit
from moe_distill import cyclic_batch_indices, manual_mlp_input


def test_bf16_decode_one_and_minus_two():
    # BF16 bit patterns: 1.0 = 0x3f80, -2.0 = 0xc000, little endian.
    arr = bf16_bytes_to_float32(bytes([0x80, 0x3F, 0x00, 0xC0]))
    assert arr.tolist() == [1.0, -2.0]


def test_experts_forward_positions_weighted_sum():
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    gate_up = torch.randn(2, 4, 8)
    down = torch.randn(2, 8, 2)
    positions = torch.tensor([[0, 1], [1, 0], [0, 1]])
    weights = torch.full((3, 2), 0.5)
    out = experts_forward_positions(x, positions, weights, gate_up, down)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_lora_init_not_saddle():
    shared = {
        "gate_proj.weight": torch.randn(512, 2048),
        "up_proj.weight": torch.randn(512, 2048),
        "down_proj.weight": torch.randn(2048, 512),
    }
    student = ReducedMoeStudent(
        [0],
        {0: 0},
        torch.randn(1, 2048),
        torch.randn(1, 1024, 2048),
        torch.randn(1, 2048, 512),
        shared,
        torch.randn(1, 2048),
    )
    assert torch.count_nonzero(student.lora_a) > 0
    assert torch.count_nonzero(student.lora_b) == 0


def test_survivor_conditional_router_kl_zero_for_copied_rows():
    torch.manual_seed(1)
    x = torch.randn(5, 16)
    teacher_router = torch.randn(8, 16)
    survivors = [1, 3, 6]
    teacher_probs = router_probs(x, teacher_router)
    student_probs = router_probs(x, teacher_router[survivors])
    target = conditional_teacher_probs(teacher_probs, survivors)
    assert router_kl(student_probs, target).abs() < 1e-6


def test_leakage_audit_detects_exact_collision():
    ids = list(range(128))
    data = {
        "english": {
            "chunks": {"calibration": ids, "validation": ids, "test": list(range(128, 256))},
            "text_sha256": "x",
            "token_ids_sha256": "x",
            "num_tokens": 256,
            "source_path": "x",
        }
    }
    assert leakage_audit(data)["status"] == "FAIL"


def test_cyclic_batch_indices_exact_size_when_batch_exceeds_tokens():
    permutation = torch.randperm(64, generator=torch.Generator().manual_seed(0))
    idx = cyclic_batch_indices(permutation, 32, 224)
    assert len(idx) == 224
    assert set(idx.tolist()) == set(range(64))


def test_cached_row_superset_is_reused(tmp_path):
    reader = object.__new__(HfRangeReader)
    reader.cache_dir = tmp_path
    tensors = tmp_path / "tensors"
    tensors.mkdir()
    (tensors / "superset.bin").write_bytes(b"aabbcc")
    (tensors / "superset.json").write_text('{"tensor":"x","rows":[1,3,7],"bytes":6}')
    meta = TensorMeta("x", "shard", "BF16", (8, 1), (0, 16))
    assert reader._read_rows_from_cached_superset(meta, (3, 7), 2) == b"bbcc"


def test_manual_mlp_input_matches_decoder_hook_small_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer

    cfg = Qwen4ExpTextConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
        layer_types=["linear_attention"],
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[],
        indexer_n_heads=None,
    )
    torch.manual_seed(0)
    layer = Qwen4ExpTextDecoderLayer(cfg, 0).eval()
    x = torch.randn(1, 5, 32)
    captured = {}

    def capture(hidden):
        captured["x"] = hidden.detach().clone()
        return torch.zeros_like(hidden)

    layer.mlp.forward = capture
    with torch.no_grad():
        layer(x.repeat(1, 1, 2), position_embeddings=None, attention_mask=None, conv_mask=None, ple_input_ids=None)
        manual = manual_mlp_input(layer, x)
    torch.testing.assert_close(captured["x"], manual)
