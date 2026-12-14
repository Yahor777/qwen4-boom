import csv
import json
from pathlib import Path

from experiments.phase5.global_optimization import remote_gguf_inventory

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase5/global_optimization"
RES = ROOT / "results/phase5/global_optimization"


def test_inventory_shape_and_overhead():
    data = json.load((RES / "gguf_inventory.json").open())["models"]
    assert len(data) == 8
    for model, item in data.items():
        assert item["tensor_count"] == 911, model
        assert 10_000_000 < item["container_metadata_alignment_bytes"] < 12_000_000, model
        assert item["logical_tensor_bytes"] < item["file_size_bytes"]


def test_exact_hypothetical_10gb_rate_point():
    rows = list(csv.DictReader((OUT / "GLOBAL_PARETO.csv").open()))
    by_name = {row["configuration"]: row for row in rows}
    q1 = by_name["hypothetical_UD-IQ1S_all_gateup_Q1_0+1GB_PLE+MTP"]
    assert int(q1["total_bytes"]) == 9_208_572_512
    assert q1["fits_10gb"] == "True"
    no_mtp = by_name["hypothetical_UD-IQ1S_all_gateup_Q1_0+1GB_PLE_no_MTP"]
    assert int(no_mtp["total_bytes"]) == 8_721_780_320


def test_hardware_bound_is_not_measurement():
    data = json.load((OUT / "HARDWARE_BOUND.json").open())
    assert data["evidence_type"].startswith("ANALYTICAL")
    assert data["upper_bounds"]["rx570_dense_weights_only_65_percent_bw_tok_per_s"] < 100
    assert data["upper_bounds"]["strict_2core_cpu_expert_compute_100_percent_utilization_tok_per_s"] < 100


def test_fetch_header_reads_only_requested_prefix(monkeypatch, tmp_path):
    class HugeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            if n < 0:
                raise AssertionError("unbounded read would buffer the whole file")
            return b"x" * n

    monkeypatch.setattr(remote_gguf_inventory.urllib.request, "urlopen", lambda *args, **kwargs: HugeResponse())
    out = tmp_path / "header.bin"
    remote_gguf_inventory.fetch_header("https://example.invalid/model.gguf", out, 16)
    assert out.read_bytes() == b"x" * 16


def test_tensor_allocation_contains_required_components():
    rows = list(csv.DictReader((OUT / "TENSOR_ALLOCATION.csv").open()))
    components = {row["component"] for row in rows}
    required = {
        "main_routed_experts",
        "token_embedding",
        "lm_head",
        "gated_deltanet",
        "sparse_attention",
        "hyper_connections",
        "mtp_routed_experts",
        "ple_projections",
        "shared_experts",
        "routers",
    }
    assert required <= components
