import importlib.util
import json
from pathlib import Path


def load_module():
    path = Path(__file__).parents[1] / "tools" / "rc1_pipeline.py"
    spec = importlib.util.spec_from_file_location("rc1_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_fails_closed_without_required_components(tmp_path, capsys):
    mod = load_module()
    rc = mod.main(["--output-dir", str(tmp_path)])
    assert rc == 2
    result = json.loads((tmp_path / "pipeline_status.json").read_text())
    assert result["status"] == "BLOCKED_MISSING_REQUIRED_COMPONENTS"
    assert sorted(result["missing_required_components"]) == ["core", "experts", "ple", "vision"]
    assert not (tmp_path / "bundle_spec.json").exists()


def test_pipeline_emits_bundle_spec_for_real_files(tmp_path):
    mod = load_module()
    paths = {}
    for name in ["core", "experts", "ple", "vision"]:
        p = tmp_path / f"{name}.bin"
        p.write_bytes((name + "-format-test").encode())
        paths[name] = p
    out = tmp_path / "out"
    argv = ["--output-dir", str(out)]
    for name, p in paths.items():
        argv += [f"--{name}", str(p), f"--{name}-codec", f"test.{name}"]
    rc = mod.main(argv)
    assert rc == 0
    spec = json.loads((out / "bundle_spec.json").read_text())
    assert len(spec["sections"]) == 4
    result = json.loads((out / "pipeline_status.json").read_text())
    assert result["status"] == "INPUTS_PRESENT_ASSEMBLY_ALLOWED"


def test_pipeline_removes_stale_bundle_spec_when_rerun_blocks(tmp_path):
    mod = load_module()
    paths = {}
    for name in ["core", "experts", "ple", "vision"]:
        p = tmp_path / f"{name}.bin"
        p.write_bytes((name + "-format-test").encode())
        paths[name] = p
    out = tmp_path / "out"
    argv = ["--output-dir", str(out)]
    for name, p in paths.items():
        argv += [f"--{name}", str(p), f"--{name}-codec", f"test.{name}"]
    assert mod.main(argv) == 0
    assert (out / "bundle_spec.json").exists()

    paths["core"].unlink()
    assert mod.main(argv) == 2
    assert not (out / "bundle_spec.json").exists()
