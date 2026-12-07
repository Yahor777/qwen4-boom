import numpy as np

from qwen4boom.compression import (
    bitplane_stats,
    subtract_delta_decode_u16,
    subtract_delta_encode_u16,
    xor_delta_decode_u16,
    xor_delta_encode_u16,
    zstd_compress,
    zstd_decompress,
)
from qwen4boom.hf_stream import float32_to_bf16_bytes, tensor_bytes_to_float32
from qwen4boom.entropy_coding import huffman_u16_measure
from qwen4boom.performance_model import RX570_POLARIS_ESTIMATE, TokenCost, estimate_tokens_per_second


def test_bf16_conversion_roundtrip_representable_values():
    vals = np.array([0.0, 1.0, -2.5, 3.141592, 1e-20, 1e20], dtype=np.float32)
    bf16 = float32_to_bf16_bytes(vals)
    back = tensor_bytes_to_float32(bf16, "BF16")
    assert float32_to_bf16_bytes(back) == bf16
    assert np.allclose(back[:3], vals[:3])


def test_zstd_exact_roundtrip():
    rng = np.random.default_rng(123)
    data = rng.integers(0, 256, size=10000, dtype=np.uint8).tobytes()
    assert zstd_decompress(zstd_compress(data, 3)) == data


def test_delta_transforms_exact():
    rng = np.random.default_rng(123)
    data = rng.integers(0, 65536, size=10000, dtype=np.uint16).astype("<u2").tobytes()
    assert xor_delta_decode_u16(xor_delta_encode_u16(data)) == data
    assert subtract_delta_decode_u16(subtract_delta_encode_u16(data)) == data


def test_bitplane_stats_exact_roundtrip():
    rng = np.random.default_rng(123)
    data = rng.integers(0, 65536, size=4096, dtype=np.uint16).astype("<u2").tobytes()
    stats = bitplane_stats(data)
    assert stats["exact_roundtrip"] is True


def test_huffman_u16_exact_roundtrip():
    rng = np.random.default_rng(123)
    data = rng.choice(2048, size=4096).astype(np.uint16).astype("<u2").tobytes()
    stats = huffman_u16_measure(data)
    assert stats["exact_roundtrip"] is True


def test_performance_model_bottleneck():
    cost = TokenCost(
        vram_bytes_per_token=1e9,
        ram_bytes_per_token=0,
        pcie_bytes_per_token=0,
        ssd_bytes_per_token=0,
        gpu_flops_per_token=1e9,
        cpu_flops_per_token=0,
    )
    result = estimate_tokens_per_second(RX570_POLARIS_ESTIMATE, cost)
    assert result["bottleneck"] == "vram_bandwidth"
    assert result["tokens_per_second_upper_bound"] == 224.0
