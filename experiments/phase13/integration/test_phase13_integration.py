#!/usr/bin/env python3

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase13" / "integration"


def read(name):
    return json.loads((OUT / name).read_text())


def test_required_phase13_artifacts_exist_and_are_not_release():
    required = [
        "PHASE13_CONTRACT.json", "KERNEL_DISPATCH.json", "KERNEL_COMPARISON.csv", "MEMORY_TRACE.csv",
        "RUNTIME_PROFILE.json", "GLOBAL_BUDGET.json", "MANIFEST.json", "ACTUAL_GENERATION.json",
        "DECISION.md", "REPRODUCE.md",
    ]
    for name in required:
        assert (OUT / name).exists(), name
    contract = read("PHASE13_CONTRACT.json")
    assert "NO_RELEASE" in contract["status"]
    assert contract["correctness"]["target_only_generation"] == "PASS_REAL_TEXT"
    assert "FAIL" in contract["correctness"]["greedy_exactness"]
    manifest = read("MANIFEST.json")
    assert manifest["byte_counts"]["compact_diagnostic_total"] == 22415513376


def test_global_budget_size_facts():
    budget = read("GLOBAL_BUDGET.json")
    assert budget["compact_diagnostic_total_bytes"] == 22415513376
    assert budget["file_breakdown"]["target_shard1_trunk"] == 9752076384
    assert budget["file_breakdown"]["target_shard2_ple_iq4nl"] == 11520258240
    assert budget["custom_component_projections"]["replace_iq4nl_ple_with_uniform_pvq17_direct"]["new_total_bytes"] == 13616453216
    assert budget["shard1_tensor_breakdown"]["groups"]["routed_experts"] == 7851737088
    frontier = budget["coordinated_phase13_size_quality_frontier"]
    assert frontier["theoretical_smallest_same_architecture_bytes"] == 9983320160
    assert "QUALITY_INTERSECTION_EMPTY" in frontier["verdict"]


def test_kernel_dispatch_and_csv_boundaries():
    dispatch = read("KERNEL_DISPATCH.json")
    assert dispatch["evidence_boundary"]["user_file_verification"] == "NOT_VERIFIED_FILE_NOT_ATTACHED_TO_AGENT1_SESSION"
    assert dispatch["required_measurements_before_release"]
    assert any(r["status"] == "PROVISIONAL_ENDPOINT_RULE" for r in dispatch["rules"])
    rows = list(csv.DictReader((OUT / "KERNEL_COMPARISON.csv").open()))
    assert len(rows) >= 13
    assert any(r["status"] == "BLOCKED" for r in rows)
    assert all("USER_REPORTED" in r["validation"] or r["status"] == "BLOCKED" for r in rows)


def test_runtime_profile_accepted_output_and_exactness_controls():
    profile = read("RUNTIME_PROFILE.json")
    assert profile["repeats_per_configuration"]["server-width2-r3"]["baseline"] == 3
    assert "rejected draft tokens excluded" in profile["accepted_output_definition"]
    assert any(x["width"] == 2 and x["speculative_accepted_tok_s"] > 0 for x in profile["width_results"])
    repeat = next(x for x in profile["width_results"] if x.get("configuration") == "server-width2-r3")
    assert abs(repeat["verification_step_ms_measured"] - 161.48166666666665) < 1e-9
    c8k = next(x for x in profile["width_results"] if x.get("configuration") == "server-width2-c8k-r3")
    assert c8k["runs_per_mode"] == {"baseline": 3, "speculative": 3}
    assert abs(c8k["baseline_accepted_tok_s"] - 14.104984970354902) < 1e-9
    assert abs(c8k["speculative_accepted_tok_s"] - 15.830342948047075) < 1e-9
    c32k = next(x for x in profile["width_results"] if x.get("configuration") == "server-width2-c32k-r3")
    assert c32k["runs_per_mode"] == {"baseline": 3, "speculative": 3}
    assert abs(c32k["baseline_accepted_tok_s"] - 13.767741264368167) < 1e-9
    assert abs(c32k["speculative_accepted_tok_s"] - 14.519367453385915) < 1e-9
    assert 32768 in profile["contexts_measured"]
    controls = profile["exactness_controls"]
    assert controls["status"] == "CONTROL_SUPPORTS_BATCHED_NUMERICS_HYPOTHESIS_NOT_PROOF"
    assert controls["rows"][0]["dflash_speculative_equals_mtp_speculative"] is True
    memory = profile["memory_batch_probe"]["width8"]
    assert memory["serial_control_bytes_equal"] is True
    assert memory["serial_batch_bytes_equal"] is False
    regions_raw = profile["memory_batch_probe"]["region_analysis_summary"]
    regions = {"attention": {"K": {"summary": regions_raw["attention_K_summary"]}, "positionwise_layer0": {"K": regions_raw["attention_K0_continuation_positions"]}}, "recurrent": {"R_summary": regions_raw["recurrent_R_summary"]}, "layout": regions_raw["layout"]}
    assert regions["layout"]["unparsed_tail_bytes"] == 0
    assert abs(regions["attention"]["K"]["summary"]["max_abs"] - 0.53887939453125) < 1e-9
    assert abs(regions["recurrent"]["R_summary"]["max_abs"] - 1.5329207181930542) < 1e-9
    pos9 = next(x for x in regions["attention"]["positionwise_layer0"]["K"] if x["position"] == 9)
    pos11 = next(x for x in regions["attention"]["positionwise_layer0"]["K"] if x["position"] == 11)
    assert pos9["unequal_elements"] == 2 and pos9["max_abs"] < 0.001
    assert pos11["unequal_elements"] == 502 and pos11["max_abs"] == 0.0625
    scaling = profile["memory_batch_probe"]["width_scaling"]
    assert abs(scaling["width2"]["attention_K_max_abs"] - 0.5224609375) < 1e-9
    assert abs(scaling["width4"]["attention_K_max_abs"] - 0.6514892578125) < 1e-9
    assert abs(scaling["width8"]["attention_K_max_abs"] - 0.53887939453125) < 1e-9
    assert [x["position"] for x in scaling["width2"]["attention_K0_continuation_positions"]] == [9, 10]
    rollback = profile["memory_batch_probe"]["rollback_width2_flush"]
    assert rollback["probe"]["rollback_flush_token"] is True
    assert abs(rollback["recurrent_R_committed_window_summary"]["max_abs"] - 1.412653923034668) < 1e-9
    assert abs(rollback["recurrent_S_summary"]["max_abs"] - 0.05293697118759155) < 1e-9
    assert rollback["layout"]["recurrent_replay_serialized"] is True
    ngram = profile["exactness"]["exactness-ngram-repeat-hit"]
    assert ngram["status"] == "PASS"
    spec_cfg = next(x for x in ngram["configs"] if x["label"] == "dflash_w4")
    assert spec_cfg["rows"][0]["metrics_delta"]["spec_decode_num_accepted_tokens_total"] == 36.0


def test_codec_asset_hashes_and_scripts_parse():
    expected = {
        "PLE_RC1_CODEBOOKS_BF16.npz": "03f89347ce8975e8c8afdeaab649824681d4816609855fa1771d5646da47d3d3",
        "PVQ_ENCODING_GRAM_BLOCKS.npz": "f9262688957b62f85bd9a6b6d328ab9ac55d75ad5c3008c2b3433bb7bc21a7f5",
    }
    for name, sha in expected.items():
        data = (ROOT / "runtime" / "rc1" / "compact_codecs" / "assets" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha
    for script in [
        ROOT / "runtime" / "rc1" / "tools" / "spec_exactness_probe.py",
        ROOT / "runtime" / "rc1" / "tools" / "analyze_memory_batch_states.py",
        ROOT / "runtime" / "rc1" / "compact_codecs" / "convert_gguf_ple_to_plenc1.py",
        ROOT / "runtime" / "rc1" / "compact_codecs" / "convert_gguf_experts_to_mqe1.py",
        ROOT / "experiments" / "phase13" / "integration" / "build_phase13_artifacts.py",
    ]:
        subprocess.check_call([sys.executable, "-m", "py_compile", str(script)])


def test_handoff_exists_and_does_not_overwrite_other_agents():
    handoff = json.loads((ROOT / "research" / "phase13" / "shared" / "agent1" / "AGENT1_HANDOFF.json").read_text())
    assert handoff["schema"] == "qwen4boom.phase13.agent1_handoff.v1"
    assert handoff["build_hash"]["patch_sha256"] == "82c9a69dbddff890bc8c5f0443cde547d86238acec4ee38a6c16aba256141839"
    assert "DFlash2 greedy exactness failure" in handoff["critical_blockers"]


def test_pack_split_names_and_legacy_kernel_headers_are_consistent():
    pack = (ROOT / "pack.ps1").read_text()
    assert "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" in pack
    assert "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf" in pack
    assert "target-shard2.gguf" not in pack
    assert "[string[]]$MoeExperts" in pack and "ConvertTo-IntList" in pack
    for rel in ["runtime/rc1/LOCAL_KERNEL_COMPARISON.ps1", "runtime/rc1/LOCAL_MICROBENCH.ps1", "runtime/rc1/LOCAL_KERNEL_COMPARISON_PHASE13.ps1"]:
        text = (ROOT / rel).read_text()
        assert "logical_weight_bytes,resident_weight_bytes,maxabs,maxrel,validation" in text
    reproduce = (OUT / "REPRODUCE.md").read_text()
    assert "memory_batch_probe.cpp" in reproduce
    assert "-I/tmp/llama-backport-test/ggml/include" in reproduce


def test_shared_handoff_contains_runtime_measurements():
    handoff = json.loads((ROOT / "research" / "phase13" / "shared" / "agent1" / "AGENT1_HANDOFF.json").read_text())
    runtime = handoff["runtime_measurement_summary"]
    assert runtime["evidence_status"] == "MEASURED_CPU_VM_NOT_RX570"
    assert any(x.get("configuration") == "server-width2-c32k-r3" for x in runtime["width_results"])
    assert runtime["rollback_width2_flush"]["probe"]["rollback_flush_token"] is True
