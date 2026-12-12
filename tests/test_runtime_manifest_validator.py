import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("validate_runtime_manifest", ROOT / "runtime/boom_final/tools/validate_runtime_manifest.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["validate_runtime_manifest"] = mod
spec.loader.exec_module(mod)


def test_runtime_manifest_accepts_minimum_shape():
    doc = {
        "schema": "qwen4-boom.runtime-manifest.v1",
        "binary": {"path": "/x/llama-server", "sha256": "0" * 64},
        "source_revision": "59b716523f1ba73be12a9f0f51eb4c072b7fa523",
        "local_patch_sha256": "1" * 64,
        "environment": {"GGML_CPU_USE_REF": "1"},
        "backend": "cpu",
        "guard": {},
        "telemetry": {},
        "measured": {"x": 1},
        "analytical": {},
    }
    res = mod.validate(doc)
    assert res["valid"], res


def test_runtime_manifest_rejects_bad_hash():
    doc = {
        "schema": "qwen4-boom.runtime-manifest.v1",
        "binary": {"path": "/x/llama-server", "sha256": "bad"},
        "source_revision": "rev",
        "local_patch_sha256": "1" * 64,
        "environment": {}, "backend": "cpu", "guard": {}, "telemetry": {}, "measured": {}, "analytical": {},
    }
    res = mod.validate(doc)
    assert not res["valid"]
    assert any(e["path"] == "binary.sha256" for e in res["errors"])
