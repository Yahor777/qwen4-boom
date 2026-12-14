import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
TOOL = ROOT / "runtime/boom_final/tools/validate_expert_recipe.py"


def recipe():
    p = {"type": "q3_K", "packed_bytes": 1000}
    return {
        "schema": "qwen4-boom.expert-recipe.v1",
        "created_utc": "test",
        "status": "PILOT",
        "full_model": False,
        "base_model": {"name": "Qwen4-35B-A3B"},
        "selection": {"method": "test", "train_val_test": "test", "selection_split": "train+val"},
        "byte_ledger": {"expert_payload_bytes": 768000, "total_package_bytes": 768000, "method": "test"},
        "layers": [{"layer_index": 0, "experts": [{"expert": e, "projections": {"gate": p, "up": p, "down": p}} for e in range(256)]}],
        "limitations": [],
    }


def run_validator(path):
    return subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True, text=True)


def test_valid_partial_recipe(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(recipe()))
    r = run_validator(f)
    assert r.returncode == 0, r.stdout
    assert json.loads(r.stdout)["valid"]


def test_missing_projection_rejected(tmp_path):
    j = recipe()
    del j["layers"][0]["experts"][0]["projections"]["down"]
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(j))
    r = run_validator(f)
    assert r.returncode != 0
    assert "missing projection down" in r.stdout


def test_byte_ledger_mismatch_rejected(tmp_path):
    j = recipe()
    j["byte_ledger"]["expert_payload_bytes"] += 1
    f = tmp_path / "badbytes.json"
    f.write_text(json.dumps(j))
    r = run_validator(f)
    assert r.returncode != 0
    assert "computed projection sum" in r.stdout
