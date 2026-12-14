#!/usr/bin/env bash
# Reproduce the mixed-domain routed activation capture used in the Phase 8 width oracle.
# Requires a local llama.cpp checkout with experiments/llama_cpp_activation_dump.patch applied and built.
# The hook writes slot-0 inputs because Qwen MoE expert slots share the same input hidden states.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
QWEN4BOOM_ROOT=${QWEN4BOOM_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}
LLAMA_CPP_ROOT=${LLAMA_CPP_ROOT:-/home/ubuntu/repos/llama.cpp}
MODEL_FIRST=${MODEL_FIRST:-/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
NGRAM_BF16=${NGRAM_BF16:-/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf}
OUT_DIR=${OUT_DIR:-$QWEN4BOOM_ROOT/data/phase8_activation_dump}
CHUNKS=${CHUNKS:-8}
MAX_PER_TENSOR=${MAX_PER_TENSOR:-4096}
CORPUS=${CORPUS:-$QWEN4BOOM_ROOT/experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt}
DOMAIN_LABELS=${DOMAIN_LABELS:-}
THREADS=${THREADS:-8}

abspath() {
  python3 -c 'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}
LLAMA_CPP_ROOT=$(abspath "$LLAMA_CPP_ROOT")
MODEL_FIRST=$(abspath "$MODEL_FIRST")
NGRAM_BF16=$(abspath "$NGRAM_BF16")
OUT_DIR=$(abspath "$OUT_DIR")
CORPUS=$(abspath "$CORPUS")

# Optional regeneration of the mixed corpus from the small domain files. The exact
# corpus used for the committed measurements is packaged beside this script because
# english_2048.txt is not present in the base branch.
if [[ "${REGENERATE_CORPUS:-0}" == "1" ]]; then
  CORPUS=$(abspath "${CORPUS_REGENERATED:-$QWEN4BOOM_ROOT/data/phase5_mixed_activation_corpus.txt}")
  QWEN4BOOM_ROOT="$QWEN4BOOM_ROOT" CORPUS_OUT="$CORPUS" python3 - <<'PY'
import os
from pathlib import Path
root = Path(os.environ['QWEN4BOOM_ROOT'])
base = root / 'data/phase2b'
files = ['english_2048.txt','russian_2048.txt','polish_2048.txt','math_2048.txt','python_2048.txt','javascript_2048.txt','json_tool_2048.txt']
arr = []
for f in files:
    arr.append([x for x in (base / f).read_text(errors='ignore').splitlines() if x.strip()])
labels = ['english','russian','polish','math','python','javascript','json_tool']
lines = []
line_labels = []
for i in range(400):
    for label, ls in zip(labels, arr):
        if i < len(ls):
            lines.append(ls[i])
            line_labels.append(label)
out = Path(os.environ['CORPUS_OUT'])
out.write_text('\n'.join(lines) + '\n')
labels_out = Path(str(out) + '.domains')
labels_out.write_text('\n'.join(line_labels) + '\n')
print(f'wrote {out} lines={len(lines)} bytes={out.stat().st_size}; labels={labels_out}')
PY
fi

if [[ -z "$DOMAIN_LABELS" ]]; then
  DOMAIN_LABELS="$CORPUS.domains"
fi
DOMAIN_LABELS=$(abspath "$DOMAIN_LABELS")

sha256sum "$CORPUS" "$DOMAIN_LABELS"
BIN="$LLAMA_CPP_ROOT/build-cpu/bin/llama-imatrix"
for required in "$BIN" "$MODEL_FIRST" "$CORPUS" "$DOMAIN_LABELS"; do
  if [[ ! -e "$required" ]]; then
    echo "missing capture input: $required" >&2
    exit 1
  fi
done
if [[ ! -x "$BIN" ]]; then
  echo "llama-imatrix is not executable: $BIN" >&2
  exit 1
fi
SECOND_SHARD="$(dirname "$MODEL_FIRST")/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
if [[ ! -e "$SECOND_SHARD" && ! -L "$SECOND_SHARD" ]]; then
  if [[ ! -e "$NGRAM_BF16" ]]; then
    echo "missing fallback second shard: $NGRAM_BF16" >&2
    exit 1
  fi
  ln -s "$NGRAM_BF16" "$SECOND_SHARD"
else
  echo "using existing second shard: $SECOND_SHARD"
fi
require_empty_output_path() {
  if [[ -L "$OUT_DIR" ]]; then
    echo "OUT_DIR must not be a symlink: $OUT_DIR" >&2
    exit 1
  fi
  if [[ -e "$OUT_DIR" ]]; then
    if [[ ! -d "$OUT_DIR" ]]; then
      echo "OUT_DIR exists and is not a directory: $OUT_DIR" >&2
      exit 1
    fi
    if [[ -n "$(find "$OUT_DIR" -mindepth 1 -print -quit)" ]]; then
      echo "OUT_DIR must be empty; choose a new directory or move the prior capture aside: $OUT_DIR" >&2
      exit 1
    fi
    rmdir "$OUT_DIR"
  fi
}

mkdir -p "$(dirname "$OUT_DIR")"
require_empty_output_path
STAGE_DIR=$(mktemp -d "${OUT_DIR}.capture.XXXXXX")
cleanup_capture() {
  if [[ -n "$STAGE_DIR" ]]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup_capture EXIT

cd "$LLAMA_CPP_ROOT/build-cpu/bin"
QWEN_ACT_DUMP_DIR="$STAGE_DIR" QWEN_ACT_MAX_PER_TENSOR="$MAX_PER_TENSOR" \
  ./llama-imatrix -m "$MODEL_FIRST" -f "$CORPUS" -c 512 --chunks "$CHUNKS" --no-ppl --fit off \
  -o "$STAGE_DIR/imatrix_capture_sideeffect.gguf" -t "$THREADS"

cp "$CORPUS" "$STAGE_DIR/capture_corpus.txt"
cp "$DOMAIN_LABELS" "$STAGE_DIR/capture_corpus.txt.domains"

FINAL_OUT_DIR="$OUT_DIR" OUT_DIR="$STAGE_DIR" CHUNKS="$CHUNKS" CORPUS_PATH="$STAGE_DIR/capture_corpus.txt" DOMAIN_LABELS_PATH="$STAGE_DIR/capture_corpus.txt.domains" python3 - <<'PYMANIFEST'
import hashlib
import json
import os
from pathlib import Path
out_dir = Path(os.environ['OUT_DIR'])
corpus = Path(os.environ['CORPUS_PATH'])
labels = Path(os.environ['DOMAIN_LABELS_PATH'])
manifest = {
    'corpus_path': os.path.join(os.environ['FINAL_OUT_DIR'], 'capture_corpus.txt'),
    'corpus_sha256': hashlib.sha256(corpus.read_bytes()).hexdigest(),
    'domain_labels_sha256': hashlib.sha256(labels.read_bytes()).hexdigest(),
    'activation_dump_dir': os.environ['FINAL_OUT_DIR'],
    'domain_labels_path': os.path.join(os.environ['FINAL_OUT_DIR'], 'capture_corpus.txt.domains'),
    'capture_command': f'llama-imatrix -c 512 --chunks {os.environ.get("CHUNKS", "8")} --no-ppl --fit off',
}
(out_dir / 'capture_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
PYMANIFEST

require_empty_output_path
mv "$STAGE_DIR" "$OUT_DIR"
STAGE_DIR=""
trap - EXIT

echo "capture complete: $OUT_DIR"
echo "run oracle with: PYTHONPATH=src:. python3 experiments/phase8/width_adaptive/run_phase8_width_oracle.py --activation-dump '$OUT_DIR'"
