import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research/phase8/gpu_residency"

def load(name):
    return list(csv.DictReader((RESEARCH / name).open()))

def test_builder_runs_and_copies_deliverables():
    subprocess.run(["python3", "experiments/phase8/gpu_residency/build_phase8_outputs.py"], cwd=ROOT, check=True)
    for name in ["WIDTH_RUNTIME.csv", "PLACEMENT_PARETO.csv", "SPECULATION_BREAK_EVEN.csv", "MEMORY_RESIDENCY.json", "INT4_CPU_BENCHMARK.csv"]:
        assert (RESEARCH / name).exists(), name

def test_exact_width_byte_accounting():
    rows = {int(r["width"]): r for r in load("WIDTH_RUNTIME.csv")}
    assert set(rows) == {96, 112, 128, 144, 256, 512}
    # q4_0/iq4_nl block: 16 nibble bytes + fp16 scale = 18 bytes per 32 weights.
    assert int(rows[128]["bytes_per_expert_layer"]) == 442368
    assert int(rows[112]["down_padded_width"]) == 128
    assert int(rows[144]["down_padded_width"]) == 160
    assert int(rows[96]["original_mtp_multimodal_complete_bytes"]) == 9_533_728_224
    assert int(rows[112]["original_mtp_multimodal_complete_bytes"]) == 10_288_702_944
    assert int(rows[128]["original_mtp_text_complete_bytes"]) == 9_763_368_160
    assert all(r["cpu_evidence"] == "MEASURED_VM_CONTROL" for r in rows.values())
    assert int(rows[112]["expert_flops_per_token_batch1_padded_execution"]) == 461_373_440
    assert int(rows[144]["expert_flops_per_token_batch1_padded_execution"]) == 587_202_560
    assert int(rows[112]["stock_uniform_bytes_per_expert_layer"]) == 442_368
    assert int(rows[144]["stock_uniform_bytes_per_expert_layer"]) == 552_960
    assert int(rows[112]["stock_uniform_text_complete_bytes"]) == 9_423_629_536
    assert int(rows[144]["stock_uniform_multimodal_complete_bytes"]) == 11_487_225_312
    assert int(rows[96]["adaptive_mtp_bytes"]) == 118_742_016
    assert int(rows[96]["multimodal_complete_bytes"]) == 9_165_678_048
    assert int(rows[112]["multimodal_complete_bytes"]) == 9_939_527_136
    assert all(int(r["gguf_tensor_alignment_padding_bytes"]) == 0 for r in rows.values())

def test_placement_schemas_and_capacity_flags():
    rows = load("PLACEMENT_PARETO.csv")
    assert {"host_required_bytes", "ram_available_for_residency_bytes", "disk_spill_bytes", "placement_feasible"} <= set(rows[0])
    for w in (256, 512):
        r = next(x for x in rows if x["context"] == "8192" and x["width"] == str(w) and x["strategy"] == "full_gpu_experts")
        assert r["placement_feasible"] == "False"
    r96 = next(x for x in rows if x["context"] == "8192" and x["width"] == "96" and x["strategy"] == "full_gpu_experts" and x["runtime_reserve_mode"] == "no_runtime_reserve")
    assert int(float(r96["mandatory_gpu_bytes_core_mtp_cache"])) == 2_267_868_672
    assert float(r96["qsa_direct_f16_step_s"]) < float(r96["qsa_current_step_s"])
    assert float(r96["accepted_tok_s_at_1p35_ideal_overlap_direct_f16_qsa"]) > float(r96["accepted_tok_s_at_1p35_ideal_overlap"])

def test_speculation_acceptance_is_capped_by_batch():
    rows = load("SPECULATION_BREAK_EVEN.csv")
    direct_only = [r for r in rows if r["feasible_at_100_if_required_acceptance_le_batch"] == "False" and r["feasible_at_100_if_required_acceptance_le_batch_direct_f16_qsa"] == "True"]
    assert len(direct_only) == 4
    for r in rows:
        n = int(r["verification_batch_positions"])
        for label, a in [("1p35", 1.35), ("1p5", 1.5), ("2p0", 2.0)]:
            key = "accepted_tok_s_at_assumed_" + label
            if n < a:
                assert r[key] == ""
    one = next(r for r in rows if r["width"] == "96" and r["verification_batch_positions"] == "1" and r["expert_reuse_model"] == "independent_random" and r["draft_cost_multiplier"] == "1.0" and r["gdn_rollback_catchup_multiplier"] == "1.0")
    assert float(one["accepted_tok_s_at_assumed_1p0"]) < 100.0

def test_memory_residency_marks_blocked_and_evidence():
    data = json.loads((RESEARCH / "MEMORY_RESIDENCY.json").read_text())
    assert "BLOCKED" in data["evidence"]
    assert str(8192) in data["cache_bytes"]
    assert len(data["widths"]) == 6
