import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase6" / "hardware_codesign"


def test_global_budget_exact_totals():
    rows = list(csv.DictReader((OUT / "GLOBAL_BUDGET.csv").open()))
    assert len(rows) == 4
    by_name = {r["configuration"]: r for r in rows}
    mtp_text = by_name["projected_qmoe0.907429_unsloth_core_scalar1_rank16_mtp_text"]
    assert int(mtp_text["text_only_total_bytes"]) == 8_887_313_360
    assert int(mtp_text["multimodal_total_bytes"]) == 8_887_313_360
    mtp_mm = by_name["projected_qmoe0.907429_unsloth_core_scalar1_rank16_mtp_multimodal"]
    assert int(mtp_mm["multimodal_total_bytes"]) == 9_790_135_504
    assert int(mtp_mm["margin_to_10gb_bytes"]) == 209_864_496
    no_mtp_mm = by_name["projected_qmoe0.907429_unsloth_core_scalar1_rank16_no_mtp_multimodal"]
    assert int(no_mtp_mm["multimodal_total_bytes"]) == 9_303_343_312
    for row in rows:
        assert row["quality_evidence"].startswith("NONE for this combination")
        assert row["evidence_type"].startswith("PROJECTED_STORAGE")
        assert int(row["margin_to_10gb_bytes"]) == 10_000_000_000 - int(row["multimodal_total_bytes"])


def test_latency_memory_hard_constraints():
    model = json.load((OUT / "LATENCY_MODEL.json").open())
    hard = model["hard_memory_constraints"]
    assert hard["strict_128k_cache_with_mtp_bytes"] == 3_690_987_520
    assert hard["strict_128k_cache_alone_exceeds_2gib"] is True
    assert hard["target_1m_cache_alone_with_mtp_bytes"] == 29_527_900_160
    assert hard["target_1m_cache_alone_exceeds_24gib_ram"] is True
    arch = model["architecture_facts"]
    assert arch["cache_bytes_per_attention_layer_token_f16"] == 2560
    assert arch["gdn_state_read_write_bytes_per_token_lower_bound"] == 125_829_120


def test_latency_scenarios_are_schedule_bounds():
    model = json.load((OUT / "LATENCY_MODEL.json").open())
    assert len(model["scenarios"]) == 18
    for scenario in model["scenarios"]:
        serialized = scenario["serialized_component_estimate_s_per_step"]
        overlap = scenario["ideal_overlap_envelope_s_per_step"]
        assert overlap <= serialized
        assert scenario["serialized_estimate_accepted_tok_per_s"] <= scenario["ideal_overlap_envelope_accepted_tok_per_s"] + 1e-9
        traffic = scenario["traffic_bytes_per_verification_step"]
        assert traffic["dense_weights"] == 1_569_460_736
        assert traffic["expert_weights_random_unique"] > 0
        assert set(scenario["optimistic_component_seconds"]) == {
            "gpu_dense_weight_or_compute_s",
            "cpu_expert_weight_or_compute_s",
            "gdn_recurrent_state_rw_s",
            "qsa_indexer_and_selected_kv_s",
            "mtp_draft_attention_s",
            "mtp_draft_weight_s",
            "mtp_catchup_attention_s",
            "mtp_catchup_weight_s",
        }


def test_phase6_microbenchmark_sources_exist():
    root = ROOT / "experiments" / "phase6" / "hardware_codesign" / "microbenchmarks"
    for name in ["CMakeLists.txt", "cpu_memory_avx2.cpp", "qmoe_packet_cpu.cpp", "stream_read.comp", "vulkan_stream.cpp"]:
        assert (root / name).is_file()
