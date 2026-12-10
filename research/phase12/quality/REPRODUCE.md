# Phase 12 — REPRODUCE

## Репозитории и зависимости

- qwen4-boom branch: `devin/phase12-quality`
- research llama.cpp base commit: `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`
- local research patch: `experiments/phase12/quality/llama_cpp_phase12_research.patch`
- Python tests: `PYTHONPATH=src python3 -m pytest -q`

Полный BF16 checkpoint не нужен и не должен скачиваться. Большие GGUF/residual/capture artifacts не коммитятся.

## Подготовка llama.cpp

```bash
cd /path/to/llama.cpp
git checkout 8b8662c3707ca0b23bfb8ff69096d34e089e8b3d
git apply /path/to/qwen4-boom/experiments/phase12/quality/llama_cpp_phase12_research.patch
cmake -B build-cuda -DGGML_CUDA=ON
cmake --build build-cuda --target llama-perplexity llama-imatrix llama-cli -j4
```

Patch является local research instrumentation, не upstream contribution.

## Capture regeneration

Пути моделей и corpus задаются в `experiments/phase12/quality/run_consecutive_capture.py`. Основная команда:

```bash
cd /path/to/qwen4-boom
python3 experiments/phase12/quality/run_consecutive_capture.py
```

Важные свойства:

- sequential batching `-b 512` обязателен для unambiguous position mapping;
- `global_pos = chunk_index*512 + local_pos`;
- regenerated reference `.kld` должен использоваться, а не старый parallel-batch reference;
- exact control должен быть near-zero перед использованием student results; reference-generation и exact-KLD hidden/MoE captures в текущем run bitwise identical;
- capture directories находятся в `/home/ubuntu/data/phase12_quality` и не коммитятся.

## Analysis

```bash
PYTHONPATH=src python3 experiments/phase12/quality/analyze_consecutive_recovery.py
```

Outputs:

- `results/phase12/quality/CONSECUTIVE_HIDDEN_PROPAGATION.csv`
- `results/phase12/quality/CONSECUTIVE_MOE_PROPAGATION.csv`
- `results/phase12/quality/CONSECUTIVE_ROUTER_CHANGES.csv`
- `results/phase12/quality/PROGRESSIVE_RECOVERY.csv`
- `results/phase12/quality/QUALITY_MATRIX.csv`
- `results/phase12/quality/QUALITY_SIZE_SPEED_PARETO.csv`

## Agent2/Agent3 layer10 handoff

Compact exact fp32 package uploaded as session attachment:

`https://app.devin.ai/attachments/059267c9-4c71-4d87-87ad-1cba7cd58b1e/phase12_layer10_handoff_corrected.tar.zst`

SHA256: `89b11be54adbe472d56c0abf6d3f0cba92c89a85acd279a1ce69105355320e7e`

Он содержит layer10 reference/student inputs, selected-id chunks, reference/student mixture outputs, QMoE replacement delta, router matrices и failed rank16 adapters. Полные hidden states 9/10/11 слишком велики для git; их positions/schema/hashes зафиксированы в `results/phase12/quality/CONSECUTIVE_LAYER_CAPTURES.json`, а regeneration выполняется командами выше.

## GPU accounting

Phase12 conservative cap: `900s`. Accounting сохраняется в `research/phase12/quality/GPU_ACCOUNTING.json`; reused artifacts добавляют zero new GPU time, но invalid/failed attempts conservatively остаются в total.
