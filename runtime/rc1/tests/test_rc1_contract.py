import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase11" / "working_model_rc1"


def load(name):
    return json.loads((OUT / name).read_text())


def test_contract_tensor_inventory_and_status():
    c = load("RC1_CONTRACT.json")
    assert c["schema_version"] == "qwen4-boom.rc1-contract.v1"
    assert c["contract_status"] == "BLOCKED_COMPONENTS_NO_QUALITY_PASS"
    assert len(c["target_model"]["tensors"]) == 911
    assert c["target_model"]["moe"]["experts_per_layer"] == 256
    assert c["target_model"]["moe"]["router_topk"] == 8
    assert c["dflash2_draft"]["target_layers_declared_in_gguf"] == [20, 24, 28, 32, 36]
    assert c["dflash2_draft"]["tokenizer_compatibility_measured"]["q8_matches_target_tokens"] is True
    assert c["rc1_status"]["BUILD_READY"] is False
    assert c["rc1_status"]["MODEL_GENERATES"] is False


def test_budget_totals_are_exact():
    c = load("RC1_CONTRACT.json")
    for row in c["physical_byte_budget"]["configurations"]:
        total = (
            row["core_excluding_mtp_bytes"]
            + row["vision_bytes"]
            + row["metadata_bytes"]
            + row["ple_bytes"]
            + row["draft_bytes"]
            + row["expert_bytes"]
        )
        assert total == row["total_bytes"]
        assert total + row["margin_to_10gb_bytes"] == 10_000_000_000
    assert c["physical_byte_budget"]["decimal_limit"] == 10_000_000_000


def test_user_reported_kernel_sensitivity_is_not_full_model_prediction():
    b = load("GLOBAL_BUDGET.json")
    s = b["user_reported_kernel_sensitivity"]
    assert s["active_expert_payload_bytes_per_token_no_reuse"] == 114181047
    assert "not full-model throughput predictions" in s["note"]
    assert s["kernel_only_seconds_at_user_reported_10p05GBps"]["width8_step_layer10_locality_projection"] > 0.029


def test_manifest_is_incomplete_and_does_not_commit_payloads():
    m = load("MANIFEST.json")
    assert m["manifest_status"] == "TEMPLATE_INCOMPLETE_NO_MODEL_PAYLOAD_COMMITTED"
    assert "model weights" in m["not_committed_by_policy"]
    assert any(x["component"] == "experts" and x["status"].startswith("MISSING") for x in m["required_components"])
