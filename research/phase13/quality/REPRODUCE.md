# Phase 13 — REPRODUCE

Классификация: deterministic reproduction instructions. Large GGUF/model artifacts не коммитятся.

## Локальные prerequisites

- branch: `devin/phase13-quality`
- CUDA build llama.cpp: `/home/ubuntu/repos/llama.cpp/build-cuda/bin`
- core surrogate: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- BF16 PLE table: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
- tokenizer: `/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json`
- sequential reference: `/home/ubuntu/data/phase12_quality/phase8_ref_sequential.kld`

Research-only llama.cpp instrumentation exported in:

```bash
experiments/phase13/quality/llama_cpp_phase13_research.patch
```

Важный fixed bug: external replacement loader обязан использовать pointer arithmetic в units of `float` before cast; wrong byte stride corrupts cache rows. Identity control обязан быть mean-domain KLD около нуля и top1=1.0 перед любыми quality claims.

## Build replacement caches

Large sparse diagnostic caches пишутся только в `/home/ubuntu/data/phase13_quality/replacements` и не коммитятся:

```bash
python3 experiments/phase13/quality/build_ple_replacements.py
```

PVQ17 encoder validating against committed Agent3 test vectors должен дать `decoded_bit_mismatches=0`.

## Downstream screen

```bash
python3 experiments/phase13/quality/run_ple_downstream.py --force
```

Outputs:

- `results/phase13/quality/QUALITY_MATRIX.csv`
- `results/phase13/quality/PLE_DOWNSTREAM_SUMMARY.json`
- `results/phase13/quality/PAIRED_UNCERTAINTY.json`

## Generation screen

```bash
python3 experiments/phase13/quality/run_generation_screen.py
```

Script использует discovery mode только чтобы найти missing row ids, затем strict final run без fallback. Только strict full-coverage run считается controlled compressed generation evidence.

## Consecutive hidden captures

```bash
python3 experiments/phase13/quality/capture_consecutive_9_12.py
```

Captures большие и потому не коммитятся. Manifest: `results/phase13/quality/CONSECUTIVE_CAPTURES_9_12.json`.

## Tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Evidence boundaries

- IQ3_XXS core + BF16/external PLE controlled surrogate не является full BF16 checkpoint.
- Tesla T4 diagnostic не является RX570/Polaris evidence.
- teacher-forced replacement не является integrated packed codec.
- strict generation control подтверждает runnable behavior только в controlled surrogate, не standalone release.
