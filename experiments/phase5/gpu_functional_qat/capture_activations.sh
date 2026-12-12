#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/ubuntu/repos/qwen4-boom}"
LLAMA_ROOT="${LLAMA_ROOT:-/home/ubuntu/repos/llama.cpp}"
CORE_GGUF="${CORE_GGUF:-/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_GGUF="${PLE_GGUF:-/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf}"
CORPUS="${CORPUS:-$REPO_ROOT/results/phase5/gpu_functional_qat/phase5_routing_corpus.txt}"
DUMP_DIR="${DUMP_DIR:-/home/ubuntu/data/phase5_activation_dump}"

rm -rf "$DUMP_DIR"
mkdir -p "$DUMP_DIR"

cd "$LLAMA_ROOT"
QWEN_ACT_DUMP_DIR="$DUMP_DIR" \
QWEN_ACT_MAX_PER_TENSOR=16000 \
QWEN_ACT_NAME_FILTER=blk.10.ffn_gate_exps \
PYTHONPATH="$REPO_ROOT/src" \
python3 "$REPO_ROOT/experiments/run_monitored.py" \
  --out "$REPO_ROOT/results/phase5/gpu_functional_qat/capture_monitor.json" \
  --cwd "$LLAMA_ROOT" -- \
  ./build-cuda/bin/llama-imatrix \
  -m "$CORE_GGUF" --ple "$PLE_GGUF" \
  -ngl 99 -cmoe -c 512 -t 4 -tb 4 --seed 20261209 \
  -f "$CORPUS" --chunks 28 \
  -o /tmp/phase5_imatrix.gguf --output-frequency 1000

CORPUS="$CORPUS" DUMP_DIR="$DUMP_DIR" CORE_GGUF="$CORE_GGUF" PLE_GGUF="$PLE_GGUF" python3 - <<'PY'
import hashlib, json, os
from pathlib import Path

corpus = Path(os.environ["CORPUS"])
h = hashlib.sha256()
with corpus.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
meta = {
    "corpus_path": str(corpus),
    "corpus_sha256": h.hexdigest(),
    "core_gguf": os.environ["CORE_GGUF"],
    "ple_gguf": os.environ["PLE_GGUF"],
    "chunks": 28,
    "seed": 20261209,
}
Path(os.environ["DUMP_DIR"], "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
