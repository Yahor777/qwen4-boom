import copy
import unittest
from joint_gate import BIND, DOMAINS, GATES, GiB, PHASES, evaluate

def fixture():
    b={k:str(i+1)*64 for i,k in enumerate(BIND[:-1])}
    b["suite_run_id"]="TEST_ONLY_NOT_MEASUREMENT"
    rows={
      "identity":dict(lineage_verified=True,teacher_repo="Qwen/Qwen4-35B-A3B",teacher_sha256="b"*64),
      "package":dict(inventory_complete=True,hashes_verified=True,files=[
        dict(path="model",role="model",sha256=b["model_sha256"],size_B=19_000_000_000),
        dict(path="vision",role="vision",sha256=b["vision_sha256"],size_B=1_000_000_000),
        dict(path="runtime",role="runtime",sha256=b["runtime_build_sha256"],size_B=1)]),
      "ram":dict(attributed_file_cache=True,process_tree=True,peak_no_counter_gap=True,physical_not_commit=True,peak_B=2*GiB,phases=sorted(PHASES)),
      "vram":dict(adapter_identity_verified=True,driver_allocations_attributed=True,dedicated_and_other_attributed=True,peak_no_counter_gap=True,peak_B=3*GiB,phases=sorted(PHASES)),
      "cpu":dict(physical_topology_verified=True,affinity_all_threads=True,smt_reported=True,peak_physical_cores=2,phases=sorted(PHASES)),
      "ssd":dict(physical_device_verified=True,start_end_aligned=True,ownership_or_conservative_total=True,no_counter_gap=True,phases=sorted(PHASES),phase_extents_ns={p:[0,10**9] for p in PHASES},intervals=[
        dict(phase=p,start_ns=0,end_ns=10**9,read_B=55_000_000,write_B=45_000_000) for p in sorted(PHASES)]),
      "speed":dict(single_request=True,final_answer_emitted=True,ids_from_target_verifier=True,excludes_drafts=True,same_clock=True,no_hidden_work=True,cold_and_warm=True,process_rc=0,ttft_ns=10**8,last_output_ns=11*10**8,total_ns=11*10**8,cold_total_ns=3*10**9,vocab_size=256,speculation=False,accepted_token_ids=list(range(101))),
      "parallel10":dict(independent_prompts=True,isolated_outputs=True,no_error=True,latencies_measured=True,per_request_quality_scored=True,outputs_verified=True,peak_active_overlap=10,completed=10),
      "vision":dict(actual_image_input=True,independent_dataset=True,predeclared_metric_pass=True,rights_cleared=True,paired_bf16=True,test_items=100),
      "quality":dict(locked_protocol_before_selection=True,independent_documents=True,paired_bf16=True,simultaneous_95pct_intervals=True,all_metrics_frozen=True,teacher_manifest_verified=True,domains=[dict(domain=d,documents=100,delta_lower95=0) for d in sorted(DOMAINS)]),
      "offline":dict(full_product_test=True,network_blocked=True,no_external_inference=True,installed_inventory_verified=True)
    }
    for k,t in (("context_128ki",131072),("context_1mi",1048576)):
        rows[k]=dict(actual_prefill=True,heldout_long_retrieval=True,predeclared_long_metric_pass=True,no_evidence_leakage=True,no_truncation=True,actual_context_tokens=t)
    return dict(binding=b,synthetic_fixture=True,target_hardware=dict(os="Windows",cpu="Ryzen 5 5600",gpu="Radeon RX 570",drive="E:",identity_sha256="e"*64),evidence=[dict(gate=g,binding=b.copy(),scope="target_joint",metrics=rows[g],evidence_ref="synthetic",evidence_sha256="a"*64,hardware_sha256="e"*64) for g in GATES])

def select(d,g): return next(e for e in d["evidence"] if e["gate"]==g)
class Check(unittest.TestCase):
    def assert_state(self,g,k,path,value):
        d=fixture();v=select(d,g)["metrics"]
        for p in path[:-1]:v=v[p]
        v[path[-1]]=value
        a=evaluate(d); self.assertEqual(a["gates"][g]["state"],k);self.assertFalse(a["release_go"])
    def test_exact_boundaries_with_hard_no_release_for_synthetic(self):
        r=evaluate(fixture());self.assertEqual({e["state"] for e in r["gates"].values()},{"PASS"});self.assertFalse(r["release_go"])
    def test_one_byte_ram_over(self): self.assert_state("ram","FAIL",["peak_B"],2*GiB+1)
    def test_one_byte_vram_over(self): self.assert_state("vram","FAIL",["peak_B"],3*GiB+1)
    def test_one_byte_payload_over(self): self.assert_state("package","FAIL",["files",0,"size_B"],19_000_000_001)
    def test_joint_disk_includes_writes(self): self.assert_state("ssd","FAIL",["intervals",0,"write_B"],45_000_001)
    def test_disk_coverage_wrong(self): self.assert_state("ssd","REJECTED",["intervals",0,"phase"],sorted(PHASES)[1])
    def test_disk_wrong_units_bool(self): self.assert_state("ssd","REJECTED",["intervals",0,"read_B"],True)
    def test_cpu_oversubscribed(self): self.assert_state("cpu","FAIL",["peak_physical_cores"],3)
    def test_ram_false_attribution(self): self.assert_state("ram","REJECTED",["attributed_file_cache"],False)
    def test_speed_missing_tokens(self): self.assert_state("speed","REJECTED",["accepted_token_ids"],[])
    def test_speed_invalid_id(self): self.assert_state("speed","REJECTED",["accepted_token_ids",5],True)
    def test_speed_guard_killed(self): self.assert_state("speed","REJECTED",["process_rc"],15)
    def test_final_answer_missing(self): self.assert_state("speed","REJECTED",["final_answer_emitted"],False)
    def test_ttft_subtracted_in_numerator_and_denominator(self):
        self.assert_state("speed","FAIL",["accepted_token_ids"],list(range(100)))
    def test_single_request_only(self): self.assert_state("speed","REJECTED",["single_request"],False)
    def test_timing_non_finite(self): self.assert_state("speed","REJECTED",["last_output_ns"],float("inf"))
    def test_context_setting_isnt_execution(self): self.assert_state("context_1mi","REJECTED",["actual_prefill"],False)
    def test_context_exact_limit(self): self.assert_state("context_128ki","FAIL",["actual_context_tokens"],131071)
    def test_parallel_no_overlap(self): self.assert_state("parallel10","FAIL",["peak_active_overlap"],1)
    def test_quality_negative_domain_does_not_get_averaged(self): self.assert_state("quality","FAIL",["domains",3,"delta_lower95"],-.001)
    def test_quality_nan(self): self.assert_state("quality","REJECTED",["domains",3,"delta_lower95"],float("nan"))
    def test_dedup(self):
        d=fixture();d["evidence"].append(copy.deepcopy(select(d,"ram")));self.assertEqual(evaluate(d)["gates"]["ram"]["state"],"REJECTED")
    def test_candidate_mixing(self):
        d=fixture();select(d,"ram")["binding"]["model_sha256"]="f"*64;self.assertEqual(evaluate(d)["gates"]["ram"]["state"],"REJECTED")
    def test_runtime_mixing(self):
        d=fixture();select(d,"ssd")["binding"]["runtime_build_sha256"]="f"*64;self.assertEqual(evaluate(d)["gates"]["ssd"]["state"],"REJECTED")
    def test_bad_inventory_binding(self): self.assert_state("package","REJECTED",["files",1,"sha256"],"d"*64)
    def test_missing_hash(self):
        d=fixture();select(d,"quality")["evidence_sha256"]="absent";self.assertEqual(evaluate(d)["gates"]["quality"]["state"],"REJECTED")
    def test_diagnostic_cannot_promote(self):
        d=fixture();select(d,"speed")["scope"]="windows_development";self.assertEqual(evaluate(d)["gates"]["speed"]["state"],"NOT_ACCEPTANCE_EVIDENCE")
    def test_empty_manifest(self):
        q=evaluate({});self.assertEqual({x["state"] for x in q["gates"].values()},{"UNKNOWN"})
    def test_warm_with_cold_missing(self): self.assert_state("speed","REJECTED",["cold_total_ns"],0)
    def test_quality_split_is_required(self): self.assert_state("quality","REJECTED",["independent_documents"],False)

    def test_stripped_synthetic_never_releases(self):
        d=fixture();d.pop("synthetic_fixture")
        self.assertFalse(evaluate(d)["eligible_for_independent_signoff"])
    def test_tool_never_grants_release(self):
        d=fixture();d["synthetic_fixture"]=False
        self.assertTrue(evaluate(d)["eligible_for_independent_signoff"])
        self.assertFalse(evaluate(d)["release_go"])
    def test_target_hardware(self):
        d=fixture();d["target_hardware"]["gpu"]="Tesla T4"
        self.assertEqual(evaluate(d)["gates"]["speed"]["state"],"REJECTED")
    def test_runtime_hash_inventory(self):self.assert_state("package","REJECTED",["files",2,"sha256"],"f"*64)
    def test_bad_accepted_id(self):self.assert_state("speed","REJECTED",["accepted_token_ids",4],2**62)
    def test_1ns_io(self):self.assert_state("ssd","REJECTED",["intervals",0,"end_ns"],1)
    def test_infinite_speed_attempt(self):self.assert_state("speed","REJECTED",["ttft_ns"],1e-320)
    def test_overlap_impossible(self):self.assert_state("parallel10","REJECTED",["peak_active_overlap"],123)
    def test_zero_ram(self):self.assert_state("ram","REJECTED",["peak_B"],0)
    def test_spec_without_exactness(self):self.assert_state("speed","REJECTED",["speculation"],True)

if __name__=="__main__":unittest.main(verbosity=2)
