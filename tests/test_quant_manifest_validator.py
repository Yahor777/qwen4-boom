import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("validate_quant_manifest", ROOT / "runtime/boom_final/tools/validate_quant_manifest.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["validate_quant_manifest"] = mod
spec.loader.exec_module(mod)


def valid_doc():
    return {
        "schema": "qwen4-boom.quant-manifest.v2",
        "status": "TEST",
        "candidate": {"path": "/x.gguf", "sha256": "0" * 64, "size_bytes": 100},
        "package": {"mmproj_bytes": 20, "total_with_mmproj_bytes": 120, "budget_bytes": 200, "headroom_bytes": 80},
        "active_estimate": {"logical_weight_mib_per_token": 1.0},
        "measured_quality": {"heldout_ppl": 1.0, "teacher_kld": 0.1},
        "selection_split": {"status": "test"},
        "limitations": ["test"],
    }


def test_quant_manifest_validates_canonical_examples():
    for path in sorted((ROOT / "results/boom_final").glob("*quant_manifest.json")):
        res = mod.validate(json.loads(path.read_text()))
        assert res["valid"], (path, res)


def test_quant_manifest_rejects_bad_package_arithmetic():
    doc = valid_doc()
    doc["package"]["headroom_bytes"] = 79
    res = mod.validate(doc)
    assert not res["valid"]
    assert any(e["path"] == "package.headroom_bytes" for e in res["errors"])
