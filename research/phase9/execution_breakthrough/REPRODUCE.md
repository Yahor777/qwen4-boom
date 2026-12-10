import csv,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"research/phase9/execution_breakthrough"
E=ROOT/"experiments/phase9/execution_breakthrough"

def rows(name):
    return list(csv.DictReader((R/name).open()))

def test_required_outputs_exist():
    for name in ["PLAN.md","DENSE_TENSOR_LEDGER.csv","ROUTING_TEMPORAL_REUSE.csv","DRAFTER_PARETO.csv","GLOBAL_FEASIBILITY.csv","HARDWARE_LOWER_BOUNDS.json","LOCAL_MICROBENCH.ps1","AGENT2_AGENT3_BUDGET_HANDOFF.json","DECISION.md","REPRODUCE.md"]:
        assert (R/name).exists(), name

def test_dense_ledger_exact_component_sum_and_scope():
    lower=json.loads((R/"HARDWARE_LOWER_BOUNDS.json").read_text())
    comp=lower["dense_components_unsloth_UD_IQ1_S"]
    assert round(sum(v["batch3_read_bytes"] for v in comp.values()))==1_569_465_056
    assert round(sum(v["batch3_read_bytes"] for k,v in comp.items() if k!="mtp_other"))==1_569_465_056
    assert "main_routed_experts" not in comp
    assert "mtp_routed_experts" not in comp
    ledger=rows("DENSE_TENSOR_LEDGER.csv")
    assert len(ledger)>400
    assert not any(r["component"]=="main_routed_experts" for r in ledger)
    out=next(r for r in ledger if r["tensor_name"]=="output.weight")
    assert float(out["target_verification_read_bytes_batch3"])==286_064_640
    assert float(out["native_mtp_draft_additional_read_bytes_batch3"])==572_129_280

def test_routing_temporal_evidence_labels():
    rr=rows("ROUTING_TEMPORAL_REUSE.csv")
    m2=next(r for r in rr if r["window_tokens"]=="2" and r["model"]=="measured_temporal_routing")
    assert abs(float(m2["unique_experts_per_layer_mean"])-12.323043052837573)<1e-9
    assert "MEASURED_ADJACENT_OVERLAP_ONLY" in m2["evidence"]
    m8=next(r for r in rr if r["window_tokens"]=="8" and r["model"]=="measured_temporal_routing")
    assert m8["unique_experts_per_layer_mean"]=="UNKNOWN"
    assert "BLOCKED" in m8["evidence"]

def test_dflash_qmoe_canonical_storage_and_latency():
    rr=rows("GLOBAL_FEASIBILITY.csv")
    r=next(x for x in rr if x["target_representation"]=="qmoe0.907_fullwidth512" and x["drafter"]=="dflash2_int8_projected" and x["routing_reuse_model"]=="aggregate_frequency_independent" and x["bandwidth_scenario"]=="rx570_assumed_145p6GBs" and x["fp32_scenario"]=="fp32_effective_sensitivity_2p55TF" and "EXTERNAL_DFLASH2_AL_T1" in x["acceptance_label"] and "SCALED" not in x["acceptance_label"])
    assert int(float(r["complete_multimodal_bytes"]))==9_698_502_096
    assert int(float(r["margin_to_10gb_bytes"]))==301_497_904
    assert abs(float(r["required_accepted_tokens_per_step_for_100toks"])-2.900632328660203)<1e-9
    assert abs(float(r["accepted_tok_s_at_listed_acceptance"])-150.1052014410632)<1e-6
    lower=json.loads((R/"HARDWARE_LOWER_BOUNDS.json").read_text())
    assert lower["dflash2_artifact"]["bf16_used_storage_bytes"]==790_326_352

def test_benchmark_contracts():
    ps=(R/"LOCAL_MICROBENCH.ps1").read_text()
    assert "glslangValidator" in ps
    assert "qsa_fp32" in ps
    assert "VULKAN_BLOCKED.log" in ps
    assert "cold_wall_ns" in ps and "median_warm_gpu_ns" in ps
    shader=(E/"vulkan/int4_routed_matvec.comp").read_text()
    assert "18u" in shader and "byte_at" in shader and "fp16 scale followed by" in shader
    cpp=(E/"vulkan_phase9_bench.cpp").read_text()
    assert "fp16_from_f32" in cpp and "CPU-reference validation failed" in cpp
    assert "VK_QUERY_TYPE_TIMESTAMP" in cpp

def test_no_unqualified_rx570_measurement_claims():
    text=(R/"DECISION.md").read_text()+"\n"+(R/"HARDWARE_LOWER_BOUNDS.json").read_text()
    assert "RX570 bandwidth/application bandwidth UNKNOWN" in text or "RX570 bandwidth NOT MEASURED" in text
    assert "measured application bandwidth" not in text.lower() or "UNKNOWN" in text
