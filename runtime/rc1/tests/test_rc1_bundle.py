import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def load_module():
    path = Path(__file__).parents[1] / "tools" / "rc1_bundle.py"
    spec = importlib.util.spec_from_file_location("rc1_bundle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_streaming_bundle_roundtrip(tmp_path):
    mod = load_module()
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    data_a = bytes(range(256)) * 17
    data_b = hashlib.sha256(b"format-test-not-model-weights").digest() * 100
    a.write_bytes(data_a)
    b.write_bytes(data_b)
    spec = {
        "schema_version": "qwen4-boom.bundle-spec.v1",
        "component_status": "FORMAT_TEST_ONLY",
        "sections": [
            {"name": "alpha", "codec": "test.raw", "source": str(a), "sha256": hashlib.sha256(data_a).hexdigest()},
            {"name": "beta", "codec": "test.raw", "source": str(b)},
        ],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    bundle = tmp_path / "test.qbmrc1"
    manifest = tmp_path / "test.manifest.json"
    result = mod.build(spec_path, bundle, manifest)
    assert result["bundle_size_bytes"] == bundle.stat().st_size
    assert len(result["sections"]) == 2
    assert result["sections"][0]["offset"] == mod.HEADER_SIZE
    assert result["sections"][1]["offset"] % mod.ALIGNMENT == 0
    assert mod.validate(bundle, manifest)["ok"] is True
    with mod.BundleReader(bundle) as reader:
        s0 = result["sections"][0]
        assert reader.read_slice(s0["offset"], len(data_a)) == data_a
        mid = len(data_a) // 2
        assert reader.read_slice(s0["offset"] + mid, 128) == data_a[mid:mid + 128]


def test_builder_fails_closed_for_missing_source(tmp_path):
    mod = load_module()
    spec = {
        "schema_version": "qwen4-boom.bundle-spec.v1",
        "sections": [{"name": "missing", "codec": "test.raw", "source": str(tmp_path / "absent.bin")}],
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    with pytest.raises(mod.BundleError, match="does not exist"):
        mod.build(p, tmp_path / "out.qbmrc1")


def test_builder_rejects_input_hash_mismatch(tmp_path):
    mod = load_module()
    src = tmp_path / "x.bin"
    src.write_bytes(b"abc")
    spec = {
        "schema_version": "qwen4-boom.bundle-spec.v1",
        "sections": [{"name": "x", "codec": "test.raw", "source": str(src), "sha256": "0" * 64}],
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    with pytest.raises(mod.BundleError, match="sha256 mismatch"):
        mod.build(p, tmp_path / "out.qbmrc1")
    assert not (tmp_path / "out.qbmrc1").exists()


def test_validator_rejects_corruption(tmp_path):
    mod = load_module()
    src = tmp_path / "x.bin"
    src.write_bytes(b"abc" * 1000)
    spec = {
        "schema_version": "qwen4-boom.bundle-spec.v1",
        "sections": [{"name": "x", "codec": "test.raw", "source": str(src)}],
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    bundle = tmp_path / "out.qbmrc1"
    manifest = tmp_path / "out.manifest.json"
    mod.build(p, bundle, manifest)
    data = bytearray(bundle.read_bytes())
    data[mod.HEADER_SIZE] ^= 1
    bundle.write_bytes(data)
    with pytest.raises(mod.BundleError, match="sha256 mismatch"):
        mod.validate(bundle, manifest)
