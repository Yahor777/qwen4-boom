import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/phase10/dflash_integration'
RES=ROOT/'results/phase10/dflash_integration'


def test_required_deliverables_exist_and_capture_sha_matches():
    required=['UPSTREAM_COMPATIBILITY.md','DFLASH_GRAPH_LEDGER.csv','REAL_ROUTING_REUSE.csv','ADAPTIVE_VERIFICATION.csv','GLOBAL_BUDGET.json','HARDWARE_FEASIBILITY.csv','DECISION.md','REPRODUCE.md','LOCAL_MICROBENCH.ps1']
    assert all((OUT/x).exists() for x in required)
    assert (OUT/'EXACTNESS_TESTS/README.md').exists()
    manifest=json.loads((RES/'input_evidence/CAPTURE_MANIFEST.json').read_text())
    budget=json.loads((OUT/'GLOBAL_BUDGET.json').read_text())
    assert budget['sha256_routing_capture']==manifest['artifacts']['layer10_expert_compact_capture_npz']['sha256']
    assert budget['routing_sha256_matches_manifest'] is True


def test_global_budget_exact_totals():
    budget=json.loads((OUT/'GLOBAL_BUDGET.json').read_text())
    for row in budget['configurations']:
        assert row['total_bytes']==sum(row[k] for k in ['core_excluding_mtp_bytes','vision_bytes','metadata_bytes','ple_bytes','draft_bytes','expert_bytes'])
        assert row['margin_to_10gb_bytes']==10_000_000_000-row['total_bytes']
    q8=next(r for r in budget['configurations'] if r['configuration']=='mixed6_ple_qmoe_experts_q8_dflash2')
    assert q8['total_bytes']==9_749_195_216
    assert q8['margin_to_10gb_bytes']==250_804_784
    fixed=next(r for r in budget['configurations'] if r['configuration']=='base17_fixedrow_minimal_qmoe_experts_bf16_gguf_dflash2')
    assert fixed['total_bytes']==9_944_700_816
    assert fixed['margin_to_10gb_bytes']==55_299_184


def test_routing_width8_measured_controls():
    rows=list(csv.DictReader((OUT/'REAL_ROUTING_REUSE.csv').open()))
    r8=next(r for r in rows if r['window']=='8')
    assert abs(float(r8['unique_experts_mean'])-26.171875)<1e-9
    assert float(r8['unique_experts_mean']) < float(r8['independent_frequency_expected_unique'])
    assert float(r8['independent_frequency_expected_unique']) < float(r8['uniform_expected_unique'])
    assert 'not extrapolated' in r8['evidence']


def test_adaptive_width8_corrected_step_and_blocked_measurements():
    rows=list(csv.DictReader((OUT/'ADAPTIVE_VERIFICATION.csv').open()))
    r=next(x for x in rows if x['policy']=='fixed_dflash2_width8_q8_0_gguf' and x['routing_model']=='uniform')
    assert abs(float(r['step_s'])-0.028899045030915747)<1e-12
    assert abs(float(r['required_accepted_tokens_per_step_for_100'])-2.8899045030915747)<1e-9
    assert r['accepted_tokens_divided_by_total_wall_time']=='BLOCKED_NO_E2E_RUNTIME'


def test_gguf_inventory_redacted_but_tokenizer_target_match_recorded():
    inv=json.loads((RES/'input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json').read_text())
    assert inv['cross_artifact']['q8_matches_target_tokens'] is True
    assert inv['cross_artifact']['q8_matches_target_merges'] is True
    assert inv['cross_artifact']['q8_matches_target_token_type'] is True
    assert inv['q8_0']['kv']['tokenizer.ggml.tokens']['redacted_large_metadata'] is True
    assert inv['target_unsloth_ud_iq1_s_shard1']['metadata_and_padding_bytes']==11_006_560
