import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1]/"runtime/boom_final/tools/captured_kvq_compressed_screen.py"


def write_qcap(path, name, arr):
    arr = np.asarray(arr, dtype=np.float32)
    n2, n1, n0 = arr.shape
    payload = arr.astype(np.float32).tobytes()
    header = bytearray()
    header += b"QCAP0001"
    header += struct.pack("<4I", len(name), 0, 4, 1)
    header += struct.pack("<4q", n0, n1, n2, 1)
    header += struct.pack("<4q", 4, n0*4, n0*n1*4, n0*n1*n2*4)
    header += struct.pack("<Q", len(payload))
    path.write_bytes(bytes(header) + name.encode() + payload)


def test_export_and_screen_tiny_capture(tmp_path):
    rng = np.random.default_rng(7)
    nt, nh, dim = 96, 2, 8
    q = rng.standard_normal((nt, nh, dim), dtype=np.float32)
    k = rng.standard_normal((nt, nh, dim), dtype=np.float32)
    v = rng.standard_normal((nt, nh, dim), dtype=np.float32)
    cap = tmp_path/"cap"; cap.mkdir()
    write_qcap(cap/"qsa_qcur-1.qcap", "qsa_qcur-1", q)
    write_qcap(cap/"qsa_kcur-1.qcap", "qsa_kcur-1", k)
    write_qcap(cap/"qsa_vcur-1.qcap", "qsa_vcur-1", v)
    data = tmp_path/"data"
    subprocess.run([sys.executable, str(TOOL), "--export", "--capture-dir", str(cap), "--output-dir", str(data), "--block-size", "16", "--checkpoint-label", "pytest-tiny"], check=True, capture_output=True)
    out = tmp_path/"screen.json"
    subprocess.run([sys.executable, str(TOOL), "--data", str(data), "--output", str(out), "--positions", "95", "--top-blocks", "2", "--tail-blocks", "1", "--jobs", "2"], check=True, capture_output=True)
    doc = json.loads(out.read_text())
    assert doc["status"] == "PASS_CAPTURED_OPERATOR_CONTROL_NOT_MODEL_QUALITY"
    assert not doc["errors"]
    assert doc["dataset"]["length"] == nt
    assert doc["dataset"]["checkpoint_label"] == "pytest-tiny"
    assert doc["comparisons"]
    assert all(0.0 <= row["exact_softmax_mass_captured"] <= 1.0 + 1e-12 for row in doc["comparisons"])
    assert doc["derived_state_bytes"]["exact_kv_per_token"] == nh*dim*2*2
    assert all("coverage_is_exact_control" in row for row in doc["comparisons"])
