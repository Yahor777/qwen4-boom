import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from mixed_rate_layout import build_index, deserialize_row, rank_before_row, scalar_decode, scalar_encode, serialize_rows, total_bytes
from phase5_common import scalar_rms_quantize_rows


def test_scalar_payload_roundtrip_matches_reference() -> None:
    rng = np.random.default_rng(7)
    row = rng.normal(size=128).astype(np.float32)
    for bits in (1, 2):
        payload, _idx, _scale = scalar_encode(row, bits)
        dec = scalar_decode(payload, bits)
        ref = scalar_rms_quantize_rows(row[None, :], bits)[0]
        assert np.array_equal(dec, ref)


def test_mixed_layout_roundtrip_boundary_rows() -> None:
    rng = np.random.default_rng(11)
    n = 1030
    rows = [rng.normal(size=128).astype(np.float32) for _ in range(n)]
    is2 = np.zeros(n, dtype=bool)
    is2[[0, 1, 511, 512, 513, 1029]] = True
    blob = serialize_rows(rows, is2)
    bitmap, counters = build_index(is2)
    assert rank_before_row(0, bitmap, counters) == 0
    assert rank_before_row(2, bitmap, counters) == 2
    assert rank_before_row(512, bitmap, counters) == 3
    assert rank_before_row(1029, bitmap, counters) == 5
    for row_id in [0, 1, 2, 511, 512, 513, 1028, 1029]:
        dec = deserialize_row(blob, row_id, n)
        ref = scalar_rms_quantize_rows(rows[row_id][None, :], 2 if is2[row_id] else 1)[0]
        assert np.array_equal(dec, ref)
    try:
        deserialize_row(blob, n, n)
        raise AssertionError("out-of-range row accepted")
    except IndexError:
        pass


def test_user_index_overhead_and_scenario_accounting() -> None:
    assert total_bytes(0) - 64 - 160003584 * 18 == 21250480
    n2 = int((3090000000 - 64 - 21250480 - 160003584 * 18) // 16)
    assert abs(n2 / 160003584 - 0.0737) < 0.0001
