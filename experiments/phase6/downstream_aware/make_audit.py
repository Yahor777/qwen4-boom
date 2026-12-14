#!/usr/bin/env python3
"""Create Phase 6 environment and data audits."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase6/downstream_aware"
DATA = Path("/home/ubuntu/data/phase6_downstream")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
LLAMA = Path("/home/ubuntu/repos/llama.cpp")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_downstream import baseline_discrepancy_from_archive


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"ERROR: {e}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    artifact_hash_file = DATA / "artifact_sha256.txt"
    artifact_hashes = {}
    if artifact_hash_file.exists():
        for line in artifact_hash_file.read_text().splitlines():
            if not line.strip():
                continue
            digest, path = line.split(None, 1)
            artifact_hashes[path] = digest
    for p in [CORE, PLE, OUT / "phase6_test_corpus.txt"]:
        if str(p) not in artifact_hashes:
            artifact_hashes[str(p)] = sha256_file(p) if p.exists() else "missing"

    llama_diff = subprocess.check_output(["git", "-C", str(LLAMA), "diff"], text=True)
    gpu_env = {
        "evidence_label": "MEASURED on NVIDIA Tesla T4 research host; not RX570 evidence",
        "nvidia_smi": cmd(["nvidia-smi"]),
        "nvidia_smi_memory": cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv"]),
        "torch": {},
        "llama_cpp": {
            "path": str(LLAMA),
            "head": cmd(["git", "-C", str(LLAMA), "rev-parse", "HEAD"]),
            "dirty_diff_sha256": hashlib.sha256(llama_diff.encode()).hexdigest(),
            "dirty_diff_bytes": len(llama_diff.encode()),
            "binary": str(LLAMA / "build-cuda/bin/llama-perplexity"),
        },
        "artifacts": {
            "core_gguf": {"path": str(CORE), "bytes": CORE.stat().st_size, "sha256": artifact_hashes.get(str(CORE))},
            "ple_gguf": {"path": str(PLE), "bytes": PLE.stat().st_size, "sha256": artifact_hashes.get(str(PLE))},
            "test_corpus": {"path": str(OUT / "phase6_test_corpus.txt"), "bytes": (OUT / "phase6_test_corpus.txt").stat().st_size, "sha256": artifact_hashes.get(str(OUT / "phase6_test_corpus.txt"))},
        },
        "disk": cmd(["df", "-h", "/home/ubuntu"]),
        "gpu_processes": cmd(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]),
    }
    try:
        import torch
        gpu_env["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as e:
        gpu_env["torch"] = {"error": str(e)}
    (OUT / "GPU_ENVIRONMENT.json").write_text(json.dumps(gpu_env, indent=2) + "\n")

    manifest = json.loads((OUT / "TEST_CORPUS_MANIFEST.json").read_text())
    data_audit = {
        "evidence_label": "MEASURED data provenance audit",
        "corpus_manifest": manifest,
        "split_policy": manifest.get("split_policy"),
        "phase5_corpus_sha256": "be02ecfe97d984f3793c9a37afd02988df1abadf3247ab214ed840ad057a5787",
        "phase6_corpus_sha256": manifest["corpus_sha256"],
        "independence": "Phase 6 corpus uses only final-20% reserved test slices; Phase 5 calibration/validation slices are not included.",
        "runtime_artifacts": gpu_env["artifacts"],
        "actual_compression_residuals": "not replayed: Phase 5 residuals were tied to the old corpus routing/captures and are not position-aligned with this independent test split",
        "limitations": [
            "controlled runtime is IQ3_XXS core + exact BF16 PLE, not a full BF16 teacher",
            "token-level base log probabilities use llama.cpp quantized uint16 storage, causing tiny nonzero zero-control KLD artifacts",
            "hidden-state probes are teacher-forced isolated intervention measurements",
        ],
    }
    audit_path = OUT / "DATA_AUDIT.json"
    baseline_discrepancy = baseline_discrepancy_from_archive()
    if baseline_discrepancy is None and audit_path.exists():
        try:
            baseline_discrepancy = json.loads(audit_path.read_text()).get("baseline_discrepancy")
        except Exception:
            pass
    if baseline_discrepancy is not None:
        data_audit["baseline_discrepancy"] = baseline_discrepancy
    audit_path.write_text(json.dumps(data_audit, indent=2) + "\n")
    print(json.dumps({"gpu_environment": str(OUT / "GPU_ENVIRONMENT.json"), "data_audit": str(OUT / "DATA_AUDIT.json")}))


if __name__ == "__main__":
    main()
