import json
from pathlib import Path
import numpy as np

from experiments.phase2c_codec_tournament import pack4, unpack4, bf16_round
from experiments.phase2c_sensitivity_codec import weighted_scale


def test_vq4_pack_roundtrip():
    rng=np.random.default_rng(1)
    idx=rng.integers(0,16,size=(7,32),dtype=np.uint8)
    out=unpack4(pack4(idx),idx.size).reshape(idx.shape)
    assert np.array_equal(idx,out)


def test_bf16_round_is_representable():
    x=np.array([0.0,1.0,-2.5,3.1415926,1e-8],dtype=np.float32)
    y=bf16_round(x)
    assert y.dtype==np.float32
    assert np.all(np.isfinite(y))
    assert np.array_equal(bf16_round(y),y)


def test_weighted_scale_matches_least_squares_for_identity():
    rng=np.random.default_rng(2)
    e=rng.normal(size=(4,8)).astype(np.float32)
    q=rng.normal(size=(4,8)).astype(np.float32)
    s=weighted_scale(e,q,hdiag=np.ones(8,dtype=np.float32))
    expected=((q*e).sum(1)/((q*q).sum(1)+1e-20)).astype(np.float32)
    # weighted_scale intentionally serializes to bf16, so compare with bf16 tolerance
    assert np.allclose(s,expected,rtol=1e-2,atol=1e-3)


def test_aligned_answer_probe_positions():
    p=Path('data/phase2c/math_answer_aligned_metadata.json')
    if not p.exists():
        return
    meta=json.loads(p.read_text())
    bad=[x for x in meta['token_meta'] if x['is_answer'] and x['local_index']%512<256]
    assert bad==[]
