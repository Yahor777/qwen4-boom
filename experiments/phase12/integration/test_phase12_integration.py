import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase12" / "integration"


def test_contract_and_budget_are_fail_closed():
    contract = json.loads((OUT / "PHASE12_CONTRACT.json").read_text())
    budget = json.loads((OUT / "GLOBAL_BUDGET.json").read_text())
    assert contract["schema_version"] == "qwen4-boom.phase12-contract.v1"
    assert contract["status"].startswith("ACTIVE_INTEGRATION_CONTRACT_ALPHA")
    assert contract["tensor_inventory"]["target_main_trunk_tensor_count"] == 881
    assert contract["tensor_inventory"]["target_nextn_prediction_tensor_count"] == 30
    assert contract["tensor_inventory"]["target_shard1_tensor_count"] == 911
    assert contract["tensor_inventory"]["target_ple_tensor_count"] == 1
    assert contract["tensor_inventory"]["target_complete_tensor_count"] == 912
    assert contract["tensor_inventory"]["draft_tensor_count"] == 81
    assert contract["gpu_ownership"]["this_vm"]["gpu_present"] is False
    assert contract["representations"]["ple"].startswith("separate ngram/PLE")
    assert contract["model_revisions"]["llama_cpp_master"]["sha"] == "39e0748777b8a47d1cf513f5f094fe7fc27f62df"
    assert "does not by itself contain" in contract["model_revisions"]["llama_cpp_master"]["evidence"]

    expected = {
        "alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16": 58203137920,
        "alpha_standard_gsq_iq3xxs_q8ple_dflash2": 38441580416,
        "alpha_standard_gsq_iq3xxs_dflash2": 28201351136,
        "alpha_compact_reference_ud_iq1s_dflash2": 22415513376,
        "flash2_engine_diagnostic": 29575984284,
    }
    for name, size in expected.items():
        assert contract["candidates"][name]["storage_bytes"] == size
        assert len(contract["candidates"][name]["file_refs"]) == len(contract["candidates"][name]["files"])
        assert budget["candidates"][name]["storage_bytes"] == size
        assert budget["size_verdicts"][name]["final_size_pass"] is False
        assert budget["size_verdicts"][name]["over_limit_bytes"] > 0


def test_manifest_hashes_match_outputs():
    manifest = json.loads((OUT / "MANIFEST.json").read_text())
    for name, meta in manifest["files"].items():
        data = (ROOT / meta["path"]).read_bytes()
        assert len(data) == meta["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == meta["sha256"]


def test_scripts_use_master_backport_and_runtime_controls():
    build = (ROOT / "build.ps1").read_text()
    run = (ROOT / "run.ps1").read_text()
    bench = (ROOT / "benchmark.ps1").read_text()
    server = (ROOT / "runtime" / "rc1" / "tools" / "benchmark_server.py").read_text()
    assert "39e0748777b8a47d1cf513f5f094fe7fc27f62df" in build
    assert "llama-master-39e074877-dflash2-backport.patch" in build
    assert "$Args" not in build + run + bench
    for text in (run, bench, server):
        assert "--lazy-mode" in text
        assert "--moe-cache-mib" in text
        assert "--reasoning-effort" in text
    assert '"-cmoe"' in server or "'-cmoe'" in server or "cmoe" in server


def test_upstream_backport_patch_contains_required_semantics():
    patch = (ROOT / "experiments" / "phase12" / "integration" / "patches" / "llama-master-39e074877-dflash2-backport.patch").read_text()
    for token in [
        "llama-ext.h",
        "LLAMA_LAYER_INPUT_ATTN_MIX",
        "dflash.target.feature_source",
        "llama_set_dflash_layer_inputs",
        "src/models/qwen4exp.cpp",
        "common/speculative.cpp",
    ]:
        assert token in patch


def test_actual_generation_is_not_fabricated_and_kernel_seed_is_blocked():
    actual = json.loads((OUT / "ACTUAL_GENERATION.json").read_text())
    assert actual["status"] == "BLOCKED_NOT_RUN_ON_THIS_VM"
    assert "synthetic" in actual["not_a_substitute"]
    rows = list(csv.DictReader(open(OUT / "KERNEL_COMPARISON.csv", newline="", encoding="utf-8")))
    assert len(rows) >= 5
    assert all(row["status"] == "BLOCKED_NO_GPU_ON_VM" for row in rows)
    assert any(row["shader"] == "int4_routed_matvec.comp" for row in rows)
    assert any(row["shader"] == "int4_q4_0_tiled.comp" for row in rows)


def test_remote_metadata_tokenizer_and_feature_evidence():
    meta = json.loads((OUT / "REMOTE_METADATA_CHECK.json").read_text())
    assert meta["target_gsq_iq3xxs_shard1"]["architecture"] == "qwen4exp"
    assert meta["target_gsq_iq3xxs_shard1"]["tensor_count"] == 911
    assert meta["target_gsq_iq3xxs_shard2_ple"]["tensor_count"] == 1
    assert meta["target_split_inventory"]["complete_split_tensor_count"] == 912
    assert meta["target_split_inventory"]["complete_count_matches_split_metadata"] is True
    assert meta["target_split_inventory"]["ple_tensor_name"] == "per_layer_token_embd.weight"
    assert meta["target_gsq_iq3xxs_shard1"]["trunk_block_count"] == 40
    assert meta["target_gsq_iq3xxs_shard1"]["chat_template_sha256"] == "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"
    assert meta["draft_gufo_q4km"]["chat_template_sha256"] == "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
    assert meta["target_gsq_iq3xxs_shard1"]["expert_count"] == 256
    assert meta["draft_gufo_q4km"]["architecture"] == "dflash"
    assert meta["draft_gufo_bf16"]["tensor_count"] == 81
    assert meta["draft_gufo_bf16"]["tensor_type_counts"] == {"bf16": 49, "f32": 32}
    assert meta["draft_gufo_q4km"]["dflash_target_feature_legacy"] == "hc_mixed"
    assert meta["draft_gufo_q4km"]["dflash_target_layers"] == [20, 24, 28, 32, 36]
    assert all(meta["cross_artifact"].values())
