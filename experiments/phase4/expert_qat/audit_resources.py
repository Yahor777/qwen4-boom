#!/usr/bin/env python3
"""Phase 4 resource, teacher, cache, and storage-format feasibility audit."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
OUT = ROOT / "results" / "phase4" / "expert_qat"


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=ROOT / "data" / "phase4_hf_cache", timeout=30)
    tensors = ck.tensors()
    gu = tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    down = tensors["model.language_model.layers.0.mlp.experts.down_proj"]
    imatrix = Path("/home/ubuntu/data/imatrix_unsloth.gguf_file")
    disk = shutil.disk_usage(ROOT)
    cache_bytes = dir_bytes(ROOT / "data" / "phase4_hf_cache") + (imatrix.stat().st_size if imatrix.exists() else 0)
    audit = {
        "evidence_type": "MEASURED_ENVIRONMENT_PLUS_ANALYTICAL_TEACHER_FEASIBILITY",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_threads": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "disk_free_bytes": disk.free,
        "pinned_repo": REPO,
        "pinned_revision": REVISION,
        "hf_metadata_access": "MEASURED_OK",
        "expert_tensor_shapes": {
            "gate_up_proj": list(gu.shape),
            "down_proj": list(down.shape),
            "dtype": gu.dtype,
            "gate_up_bytes_per_layer": gu.nbytes,
            "down_bytes_per_layer": down.nbytes,
        },
        "imatrix": {
            "path": str(imatrix),
            "exists": imatrix.exists(),
            "bytes": imatrix.stat().st_size if imatrix.exists() else 0,
            "expected_sha256": "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694",
            "scope": "aggregate counts/sums/second moments only; no per-token rows, router probabilities, or domain labels",
        },
        "local_model_files": {
            "ista_iq3_gguf_present": Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf").exists(),
            "bf16_ple_gguf_present": Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf").exists(),
        },
        "cache_bytes_including_imatrix": cache_bytes,
        "cache_budget_bytes": 2 * 1024**3,
        "bf16_teacher_end_to_end": {
            "available": False,
            "reason": "full BF16 checkpoint is about 105.842 GiB, no GPU is attached, CPU RAM is about 31 GiB, and full-model BF16 teacher logits cannot be produced within the 2 GiB checkpoint cache budget",
            "consequence": "final quality verdict cannot be GO; at best this session can produce local/SURROGATE QAT feasibility evidence",
        },
        "iq3_runtime_teacher_warning": "the local ISTA IQ3 GGUF runtime is not a BF16 teacher and cannot prove preservation of original BF16 quality",
        "native_gguf_format_assessment": {
            "evidence_type": "ANALYTICAL",
            "simple_affine_group64_128_256_native": False,
            "simple_nonuniform_group64_128_256_native": False,
            "nearest_native_types": ["Q4_1/Q5_1 affine group32", "Q2_K/Q3_K/Q4_K superblock formats", "IQ2/IQ3/IQ4 importance-matrix-dependent formats"],
            "consequence": "the custom QATPACK prototype is physically serializable but not plug-compatible with llama.cpp/GGUF without a new quantization type or a conversion into native K/IQ layouts",
        },
    }
    (OUT / "resource_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"out": str(OUT / "resource_audit.json"), "cache_bytes": cache_bytes}, indent=2))


if __name__ == "__main__":
    main()
