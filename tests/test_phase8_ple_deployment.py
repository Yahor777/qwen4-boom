import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from external_formats import dequantize_signed_q2_0, dequantize_vq3_64, quantize_signed_q2_0, quantize_vq3_64
from runtime_reference import TOTAL_ROWS, VALID_ROW_END, bf16_from_u16, head_for_rows, splitmix64_uniform

OUT = ROOT / "results" / "phase8" / "ple_deployment"


def test_runtime_artifacts_and_config() -> None:
    cfg = json.loads((OUT / "FROZEN_SELECTOR_CONFIG.json").read_text())
    assert cfg["total_rows"] == TOTAL_ROWS
    assert cfg["valid_row_end"] == VALID_ROW_END
    assert cfg["trailing_unaddressed_rows"] == 498
    assert set(cfg["fractions"]) == {"0.07", "0.1", "0.2", "0.42"}
    z = np.load(OUT / "MIXED_RATE_TEST_VECTORS.npz")
    assert len(z["row_id"]) == 418
    assert len(np.unique(z["row_id"])) == 418
    assert np.all((z["assignment_bits"] == 1) | (z["assignment_bits"] == 2))


def test_head_ranges_and_trailing_padding_rule() -> None:
    heads = head_for_rows(np.array([0, VALID_ROW_END - 1], dtype=np.int64))
    assert heads.tolist() == [0, 15]
    try:
        head_for_rows(np.array([VALID_ROW_END], dtype=np.int64))
        raise AssertionError("trailing row accepted")
    except ValueError:
        pass


def test_splitmix_control_deterministic() -> None:
    z = np.load(OUT / "MIXED_RATE_TEST_VECTORS.npz")
    raw = z["splitmix64_raw"].astype(np.uint64)
    assert np.array_equal((raw.astype(np.float64) / float(1 << 64) < 0.07), splitmix64_uniform(z["row_id"]) < 0.07)


def test_external_format_pack_depack_roundtrip() -> None:
    z = np.load(OUT / "MIXED_RATE_TEST_VECTORS.npz")
    x = bf16_from_u16(z["row_bf16_u16"][:32])
    for quant, dequant in ((quantize_signed_q2_0, dequantize_signed_q2_0), (quantize_vq3_64, dequantize_vq3_64)):
        packed, recon = quant(x)
        assert np.array_equal(recon, dequant(packed))


def test_external_format_zero_rows() -> None:
    x = np.zeros((2, 128), dtype=np.float32)
    p, q = quantize_signed_q2_0(x)
    assert np.all(p[:, :, :2] == 0)
    assert np.array_equal(q, x)
    p, q = quantize_vq3_64(x)
    assert p.sum() == 0
    assert np.array_equal(q, x)
