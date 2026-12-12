import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase15/integration"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_phase15_exact_lamq_size_ledger():
    contract = load("PHASE15_CONTRACT.json")
    c = contract["candidates"]
    assert c["lamq118_vision25_native_reference"]["package_bytes"] == 19_912_707_120
    assert c["lamq118_vision40_native_reference"]["package_bytes"] == 19_996_431_259
    assert c["lamq118_vision40_native_reference"]["headroom_bytes"] == 3_568_741
    assert c["boom_ready_ud_iq1s_phase14_fallback"]["package_bytes"] == 22_175_156_768
    assert c["boom_ready_ud_iq1s_phase14_fallback"]["headroom_bytes"] < 0


def test_candidate_lock_is_provisional_and_does_not_overclaim():
    lock = load("CANDIDATE_LOCK.json")
    assert lock["status"] == "PROVISIONAL_NOT_QUALITY_LOCKED"
    assert lock["primary_route"]["id"] == "B_GGUF_COMPATIBLE_CUSTOM_PLE"
    assert "artifact" in " ".join(lock["primary_route"]["blockers"])
    contract = load("PHASE15_CONTRACT.json")
    assert contract["acceptance_status"]["TARGET_HARDWARE_PASS"].startswith("UNVERIFIED")
    assert contract["acceptance_status"]["SPEC_EXACT_PASS"].startswith("FAIL")
    assert contract["decimal_size_limit_bytes"] == 20_000_000_000


def test_hf_inventory_has_exact_lfs_sha256():
    inv = load("HF_ARTIFACT_INVENTORY.json")
    lamq = inv["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"]
    assert lamq["total_listed_bytes"] == 19_773_080_469
    ple = next(x for x in lamq["files"] if x["path"] == "ple_ngram.bin")
    assert ple["size_bytes"] == 6_712_925_184
    assert len(ple["lfs_sha256"]) == 64
