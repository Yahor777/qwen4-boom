#!/usr/bin/env bash
set -euo pipefail
out=/home/ubuntu/sprint-speed-audit/resident-reap128
mkdir -p "$out/parts"
cd /home/ubuntu/repos/qwen4-boom
gh release download boom-reap66-experimental-20261214 --pattern 'TableFree-REAP128-noNextn.gguf.part*' --dir "$out/parts" --clobber
cat "$out/parts"/TableFree-REAP128-noNextn.gguf.part* > "$out/TableFree-REAP128-noNextn.gguf"
bytes=$(stat -c %s "$out/TableFree-REAP128-noNextn.gguf")
sha=$(sha256sum "$out/TableFree-REAP128-noNextn.gguf" | awk '{print $1}')
echo "bytes=$bytes sha256=$sha"
test "$bytes" = 8801749184
test "$sha" = 17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19
