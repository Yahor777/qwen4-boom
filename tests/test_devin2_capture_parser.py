import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime' / 'boom_final' / 'tools'))
from devin2_parse_capture import CaptureFormatError, decode_numeric_payload, parse_tfile, parse_xfile


def test_bf16_bit_conversion():
    vals = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    bf16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    out = decode_numeric_payload(bf16.tobytes(), 30, len(vals))
    assert np.allclose(out, vals, rtol=0, atol=2**-8)
    assert out[0] != 16256.0


def test_xfile_strict_bf16(tmp_path):
    vals = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)
    bf16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    ids = np.array([3, 4], dtype=np.int32)
    p = tmp_path / 'x.bin'
    with p.open('wb') as f:
        f.write(struct.pack('<4q', 1, 4, 2, 30))
        f.write(bf16.tobytes())
        f.write(ids.tobytes())
    rows, idrows, typ, ne0, nids = parse_xfile(p)[0]
    assert typ == 30 and ne0 == 4 and nids == 2
    assert np.allclose(rows[0], vals, atol=2**-8)
    assert np.array_equal(idrows[0], ids)


def test_xfile_rejects_partial_header(tmp_path):
    p = tmp_path / 'bad.bin'
    p.write_bytes(struct.pack('<4q', 1, 4, 2, 0) + b'x')
    with pytest.raises(CaptureFormatError, match='truncated x row|partial x header'):
        parse_xfile(p)


def test_tfile_requires_exact_type_and_shape(tmp_path):
    p = tmp_path / 't.bin'
    data = np.array([1, 2, 3, 4], dtype=np.float32).tobytes()
    with p.open('wb') as f:
        f.write(struct.pack('<8q', 2, 2, 1, 0, 4, 8, 8, len(data)))
        f.write(data)
    rec = parse_tfile(p)
    assert len(rec) == 1 and rec[0][2] == 0
    with pytest.raises(CaptureFormatError):
        decode_numeric_payload(data + b'x', 0, 4)
