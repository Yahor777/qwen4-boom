from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "runtime" / "boom_final" / "tools"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


fba = load("file_backed_attribution", TOOLS / "file_backed_attribution.py")
winattr = load("windows_file_backed_attribution", TOOLS / "windows_file_backed_attribution.py")


def sample_smaps() -> str:
    return """00400000-00402000 r--p 00000000 fd:01 123 /model.gguf
Size:                  8 kB
KernelPageSize:        4 kB
MMUPageSize:           4 kB
Rss:                   8 kB
Pss:                   4 kB
Shared_Clean:          4 kB
Shared_Dirty:          0 kB
Private_Clean:         4 kB
Private_Dirty:         0 kB
Anonymous:             0 kB
VmFlags: rd
00600000-00602000 rw-p 00000000 00:00 0
Size:                  8 kB
KernelPageSize:        4 kB
MMUPageSize:           4 kB
Rss:                   8 kB
Pss:                   8 kB
Shared_Clean:          0 kB
Shared_Dirty:          0 kB
Private_Clean:         0 kB
Private_Dirty:         8 kB
Anonymous:             8 kB
VmFlags: rd wr
"""


def test_parse_and_aggregate_categories():
    entries = fba.parse_smaps_text(sample_smaps())
    assert len(entries) == 2
    assert entries[0].path == "/model.gguf"
    assert entries[0].file_backed
    assert not entries[1].file_backed
    summary = fba.AttributionSummary(entries, "/model.gguf").as_dict()
    assert summary["rss_bytes"] == 8192
    assert summary["shared_clean_bytes"] == 4096
    assert summary["private_clean_bytes"] == 4096
    assert summary["estimated_resident_file_backed_bytes"] == 8192
    assert summary["process_nonfile_mapping_rss_bytes"] == 8192
    assert summary["process_anonymous_field_bytes"] == 8192


def test_private_file_copy_is_anonymous_not_file_backed_estimate():
    text = sample_smaps().replace("Anonymous:             0 kB", "Anonymous:             4 kB", 1)
    entries = fba.parse_smaps_text(text)
    summary = fba.AttributionSummary(entries, "/model.gguf").as_dict()
    assert summary["anonymous_bytes_inside_file_mappings"] == 4096
    assert summary["estimated_resident_file_backed_bytes"] == 4096


def test_malformed_duplicate_and_invariant_failure_injection():
    try:
        fba.parse_smaps_text("Rss: 4 kB\n")
        assert False, "field before header must fail"
    except fba.AttributionError:
        pass
    dup = sample_smaps().replace("Anonymous:             0 kB", "Anonymous:             0 kB\nAnonymous:             0 kB", 1)
    try:
        fba.parse_smaps_text(dup)
        assert False, "duplicate field must fail"
    except fba.AttributionError:
        pass
    bad = sample_smaps().replace("Rss:                   8 kB", "Rss:                  12 kB", 1)
    try:
        fba.parse_smaps_text(bad)
        assert False, "rss invariant must fail"
    except fba.AttributionError:
        pass


def test_linux_synthetic_measurement_passes(tmp_path):
    out = tmp_path / "measurement.json"
    proc = subprocess.run([sys.executable, str(TOOLS / "measure_file_backed_attribution.py"), "--output", str(out)], text=True, capture_output=True, timeout=20)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out.read_text())
    assert data["status"] == "PASS_LINUX_FILE_BACKED_ATTRIBUTION_CONTROL"
    assert data["anonymous_control"]["smaps_rss_bytes"] == data["anonymous_control"]["touched_bytes"]
    assert data["anonymous_control"]["pagemap_minus_smaps_rss_bytes"] == 0
    assert data["shared_file_control"]["shared_clean_bytes"] > 0
    assert data["shared_file_control"]["shared_dirty_bytes"] >= data["shared_file_control"]["intended_dirty_bytes"]
    assert data["private_file_control"]["anonymous_bytes_inside_file_mappings"] >= data["private_file_control"]["intended_dirty_bytes"]
    assert data["private_file_control"]["pagemap_minus_smaps_rss_bytes"] == 0


def test_windows_contract_reflects_coordinator_synthetic_validation():
    contract = winattr.implementation_contract()
    assert contract["status"] == "WINDOWS_PROTOTYPE_SYNTHETIC_AND_SINGLE_LIVE_LLAMA_VALIDATED_NOT_STRICT_GATE"
    assert any("VirtualQuery" in x for x in contract["supported_api_inputs"])
    assert any("share-count" in x for x in contract["uncertainties_requiring_windows_validation"])
    if sys.platform != "win32":
        try:
            winattr.scan_process_memory(0)
            assert False, "non-Windows execution must fail closed"
        except winattr.WindowsAttributionError:
            pass


def test_guard_connects_interface_without_changing_semantics():
    src = (TOOLS / "windows_resource_guard.py").read_text()
    assert "file_backed_attribution_interface" in src
    assert "INTERFACE_CONNECTED_NOT_COLLECTED_BY_GUARD" in src
    assert "system cache bytes are global upper-bound telemetry, not exact per-process file-backed/page-cache attribution" in src
