"""Regression probes for evidence collection. No model or Windows installation needed."""
import io
import json
import sys
from unittest.mock import Mock, patch

import pytest

from runtime.boom_final.tools import analyze_runtime_attribution_gap as attribution
from runtime.boom_final.tools import server_speed_benchmark, windows_server_benchmark
from runtime.boom_final.tools import validate_runtime_manifest as manifest
from runtime.boom_final.tools import windows_resource_guard as guard


def test_manifest_rejects_nonfinite_and_hash_suffix():
    doc = dict(schema=manifest.SCHEMA, binary=dict(path="server", sha256="a"*64),
               local_patch_sha256="b"*64, source_revision="abc", backend="cpu",
               environment={}, guard={}, telemetry={}, analytical={}, measured={"samples":[1.]})
    assert manifest.validate(doc)["valid"]
    for value in (float("nan"),float("inf"),float("-inf")):
        doc["measured"]["samples"] = [value]
        assert not manifest.validate(doc)["valid"]
    doc["measured"]["samples"] = [1.]
    doc["binary"]["sha256"] += "\n"
    assert not manifest.validate(doc)["valid"]
    assert not manifest.validate([])["valid"]


def argv(tmp_path, *options):
    return ["guard","--output-dir",str(tmp_path),"--estimated-rss-bytes","1",
            *options,"--",sys.executable,"-c","import time; time.sleep(3)"]


@pytest.mark.parametrize("value",["nan","inf","-1"])
def test_invalid_limit(tmp_path,monkeypatch,value):
    monkeypatch.setattr(sys,"argv",argv(tmp_path,"--max-physical-disk-bps",value))
    with pytest.raises(SystemExit) as exc:
        guard.main()
    assert exc.value.code == 2


def test_missing_disk_prevents_launch(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,"argv",argv(tmp_path,"--max-physical-disk-bps","100000000"))
    with patch.object(guard.subprocess,"Popen") as popen:
        assert guard.main() == 2
        popen.assert_not_called()
    result = json.loads((tmp_path/"guarded_guard.json").read_text())
    assert result["status"] == "BLOCKED_PHYSICAL_DISK_UNAVAILABLE"


def test_invalid_first_disk_rate_prevents_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", argv(tmp_path, "--max-physical-disk-bps", "100000000"))
    with patch.object(guard, "WinPdhDisk") as disk, patch.object(guard.subprocess, "Popen") as popen:
        disk.return_value.supported = True
        disk.return_value.sample.side_effect = OSError("invalid PDH write rate")
        assert guard.main() == 2
        popen.assert_not_called()
        disk.return_value.close.assert_called_once()
    result = json.loads((tmp_path / "guarded_guard.json").read_text())
    assert result["status"] == "BLOCKED_PHYSICAL_DISK_UNAVAILABLE"
    assert "invalid PDH write rate" in result["physical_disk"]["status"]


def test_failed_disk_stops_child(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,"argv",argv(tmp_path,"--max-physical-disk-bps","100000000"))
    with patch.object(guard,"WinPdhDisk") as disk:
        disk.return_value.supported = True
        disk.return_value.sample.side_effect = [
            dict(read_bps=0, write_bps=0, total_bps=0), OSError("PDH failure")
        ]
        assert guard.main() == 1
    result = json.loads((tmp_path/"guarded_guard.json").read_text())
    assert result["stop_reason"] == "physical_disk_counter_failed"
    assert result["physical_disk_integrated_bytes_approx"] is None


@pytest.mark.parametrize("telemetry,expected", [
    ({}, None),
    ({"physical_disk_integrated_bytes_approx": None}, None),
    ({"physical_disk_integrated_bytes_approx": {"read_bytes": 0}}, 0),
    ({"physical_disk_integrated_bytes_approx": {"read_bytes": 4096}}, 4096),
])
def test_attribution_preserves_disk_availability(tmp_path, monkeypatch, telemetry, expected):
    summary = tmp_path / "summary.json"
    source = tmp_path / "guard.json"
    output = tmp_path / "report.json"
    summary.write_text("{}")
    source.write_text(json.dumps(telemetry))
    monkeypatch.setattr(sys, "argv", ["analyze", "--summary", str(summary),
                                      "--guard", str(source), "--output", str(output)])
    assert attribution.main() == 0
    peak = json.loads(output.read_text())["measured_guard_peak"]
    assert peak["physical_read_bytes_integral_approx"] == expected


def test_invalid_pdh_status():
    disk = guard.WinPdhDisk("")
    disk.supported = True
    disk.query = 1
    disk.pdh = Mock()
    disk.pdh.PdhCollectQueryData.return_value = 1
    with pytest.raises(OSError):
        disk.sample()


def test_affinity_mismatch_stops_child(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", argv(tmp_path, "--affinity", "0,1"))
    with patch.object(guard.psutil.Process, "cpu_affinity", return_value=[0]):
        assert guard.main() == 3
    result = json.loads((tmp_path/"guarded_guard.json").read_text())
    assert result["status"] == "FAIL_CPU_AFFINITY"


def test_disk_counter_identity_and_writes():
    before = dict(key="PhysicalDrive1", read_bytes=10, write_bytes=15)
    after = dict(key="PhysicalDrive1", read_bytes=30, write_bytes=31)
    assert windows_server_benchmark.disk_delta(before, after) == (20, 16)
    for override in [dict(key="all_physical_drives"), dict(write_bytes=14), dict(read_bytes=9)]:
        with pytest.raises(ValueError):
            windows_server_benchmark.disk_delta(before, {**after, **override})
    with patch.object(windows_server_benchmark.psutil, "disk_io_counters", return_value={}):
        with pytest.raises(RuntimeError):
            windows_server_benchmark.physical_disk_read_bytes("model.gguf")


def test_mapped_counter_missing():
    module = windows_server_benchmark
    counters = {"PhysicalDrive0": Mock(read_bytes=3, write_bytes=4)}
    with patch.object(module.psutil, "disk_io_counters", return_value=counters) as poll, \
            patch.object(module, "Path") as path, \
            patch.object(module.subprocess, "check_output", return_value=b"1"):
        path.return_value.resolve.return_value.drive = "E:"
        with pytest.raises(RuntimeError, match="telemetry unavailable"):
            module.physical_disk_read_bytes("model.gguf")
        poll.assert_called_once_with(perdisk=True, nowrap=False)


@pytest.mark.parametrize("module", [server_speed_benchmark, windows_server_benchmark])
@pytest.mark.parametrize("prompt,predicted", [(True, 1), (-1, 1), (2, 3), (2, True)])
def test_inconsistent_usage(module, prompt, predicted):
    event = {"usage": {"completion_tokens": 1, "prompt_tokens": prompt},
             "timings": {"predicted_n": predicted}}
    stream = io.BytesIO(("data: " + json.dumps(event) + "\ndata: [DONE]\n").encode())
    with patch.object(module.urllib.request, "urlopen", return_value=stream):
        with pytest.raises(ValueError):
            module.stream_completion("http://localhost", "test", 1, 10)


@pytest.mark.parametrize("module",[server_speed_benchmark,windows_server_benchmark])
@pytest.mark.parametrize("count",[1,True,1.1,2,"1",-1])
def test_stream_accounting(module,count):
    event = {"choices":[{"delta":{"content":"answer"},"finish_reason":"length"}],
             "usage":{"completion_tokens":count},"timings":{"draft_n":10}}
    stream = io.BytesIO(("data: "+json.dumps(event)+"\ndata: [DONE]\n").encode())
    with patch.object(module.urllib.request,"urlopen",return_value=stream):
        if type(count) is not int or count != 1:
            with pytest.raises(ValueError):
                module.stream_completion("http://localhost","test",1,10)
        else:
            run = module.stream_completion("http://localhost","test",1,10)
            assert run["accepted_output_tokens_per_second"] == 1/run["wall_seconds"]
            assert run["accepted_output_tokens_per_second_after_ttft"] is None


@pytest.mark.parametrize("module", [server_speed_benchmark, windows_server_benchmark])
@pytest.mark.parametrize("suffix", [
    "",
    "data: bad json\ndata: [DONE]\n",
    'data: {"usage":{"completion_tokens":1}}\ndata: [DONE]\n',
])
def test_corrupt_stream(module, suffix):
    first = 'data: {"usage":{"completion_tokens":1}}\n'
    with patch.object(module.urllib.request, "urlopen", return_value=io.BytesIO((first+suffix).encode())):
        with pytest.raises(ValueError):
            module.stream_completion("http://localhost", "test", 1, 10)
