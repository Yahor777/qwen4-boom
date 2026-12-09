#!/usr/bin/env bash
# Reproduce the bounded mixed-domain routed activation capture used in the Phase 5/6 subset screens.
# Requires a local llama.cpp checkout with experiments/llama_cpp_activation_dump.patch applied and built.
# The hook writes slot-0 inputs because Qwen MoE expert slots share the same input hidden states.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
QWEN4BOOM_ROOT=${QWEN4BOOM_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}
LLAMA_CPP_ROOT=${LLAMA_CPP_ROOT:-/home/ubuntu/repos/llama.cpp}
MODEL_FIRST=${MODEL_FIRST:-/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
NGRAM_BF16=${NGRAM_BF16:-/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf}
OUT_DIR=${OUT_DIR:-$QWEN4BOOM_ROOT/data/phase5_activation_dump_test}
CORPUS=${CORPUS:-$SCRIPT_DIR/mixed_activation_corpus.txt}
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
mkdir -p "$(dirname "$OUT_DIR")"
STAGE_DIR=$(mktemp -d "${OUT_DIR}.capture.XXXXXX")
cleanup_capture() {
  if [[ -n "$STAGE_DIR" ]]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup_capture EXIT

cd "$LLAMA_CPP_ROOT/build-cpu/bin"
QWEN_ACT_DUMP_DIR="$STAGE_DIR" QWEN_ACT_MAX_PER_TENSOR=1024 \
  ./llama-imatrix -m "$MODEL_FIRST" -f "$CORPUS" -c 512 --chunks 2 --no-ppl --fit off \
  -o "$STAGE_DIR/imatrix_capture_sideeffect.gguf" -t "$THREADS"

cp "$CORPUS" "$STAGE_DIR/capture_corpus.txt"
cp "$DOMAIN_LABELS" "$STAGE_DIR/capture_corpus.txt.domains"

OUT_DIR="$STAGE_DIR" FINAL_OUT_DIR="$OUT_DIR" CORPUS_PATH="$STAGE_DIR/capture_corpus.txt" DOMAIN_LABELS_PATH="$STAGE_DIR/capture_corpus.txt.domains" python3 - <<'PYMANIFEST'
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
    'capture_command': 'llama-imatrix -c 512 --chunks 2 --no-ppl --fit off',
}
(out_dir / 'capture_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
PYMANIFEST

STAGE_DIR="$STAGE_DIR" FINAL_OUT_DIR="$OUT_DIR" python3 - <<'PYINSTALL'
import os
import shutil
import tempfile
from pathlib import Path
stage = Path(os.environ['STAGE_DIR'])
out = Path(os.environ['FINAL_OUT_DIR'])
out.mkdir(parents=True, exist_ok=True)
new_files = {p.name: p for p in stage.iterdir() if p.is_file()}
fixed_names = {'imatrix_capture_sideeffect.gguf', 'capture_manifest.json', 'capture_corpus.txt', 'capture_corpus.txt.domains'}
managed = set(new_files)
for p in out.iterdir():
    if p.is_file() and (p.name.startswith('blk_') or p.name in fixed_names):
        managed.add(p.name)
backup = Path(tempfile.mkdtemp(prefix=out.name + '.rollback.', dir=out.parent))
replaced = []
installed = []
try:
    for name in sorted(managed):
        dest = out / name
        if dest.exists() or dest.is_symlink():
            os.replace(dest, backup / name)
            replaced.append(name)
    for name, src in sorted(new_files.items()):
        os.replace(src, out / name)
        installed.append(name)
    shutil.rmtree(backup)
except Exception:
    for name in installed:
        try:
            (out / name).unlink()
        except FileNotFoundError:
            pass
    for name in reversed(replaced):
        backup_file = backup / name
        if backup_file.exists():
            os.replace(backup_file, out / name)
    shutil.rmtree(backup, ignore_errors=True)
    raise
PYINSTALL
rm -rf "$STAGE_DIR"
STAGE_DIR=""
trap - EXIT

echo "capture complete: $OUT_DIR"
echo "run screen with: PYTHONPATH=src:. python3 experiments/phase6/entropy_expert_coding/run_phase6_screen.py --activation-dump '$OUT_DIR' --experts 32"
