# Phase 10 reproduction

## Scope

Controlled surrogate only: IQ3_XXS core + exact BF16 PLE. Не full-BF16 proof, не RX570 evidence, не integrated deployable codec validation.

## Inputs

- repo branch: `devin/phase10-causal-rate-distortion`
- base PR34 head: `4c5a6c473d2779f108ad23ed05e92fb9697fbadd`
- core GGUF: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- BF16 PLE: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
- corpus: `data/phase8/independent_domains/phase8_balanced_corpus.txt`
- reference: `/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld`
- research llama.cpp patch: `experiments/phase10/causal_rate_distortion/llama_cpp_research.patch`, sha256 chunks `574b7317:47463dd9:290a1ea8:d4ad4638:caf47dc6:8142da7e:fedb4234:ff199f32`

## Runtime patch

Use the local research llama.cpp checkout at base `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`; apply `llama_cpp_research.patch`, then build CUDA `llama-perplexity` and `llama-imatrix`. Do not push llama.cpp changes upstream.

## Value recovery

```bash
python3 experiments/phase10/causal_rate_distortion/run_value_recovery.py --refinement-alpha 0.875,0.9375
```

If captures already exist and must only be summarized:

```bash
python3 experiments/phase10/causal_rate_distortion/run_value_recovery.py --skip-gpu --refinement-alpha 0.875,0.9375
```

Endpoints alpha0/1 intentionally reuse Phase9 `quantized_quantized`/`quantized_exact` captures because K is fixed quantized and endpoint semantics are unchanged.

## Router curve

```bash
python3 experiments/phase10/causal_rate_distortion/capture_value_recovery_router.py
```

## Direction diagnostic

Build frozen document-independent directions:

```bash
python3 experiments/phase10/causal_rate_distortion/build_value_directions.py
```

Run/summarize direction arms:

```bash
python3 experiments/phase10/causal_rate_distortion/run_value_directions.py
```

Arms: actual full residual, random norm-matched, dominant32 norm-matched, remaining96 norm-matched, dominant32 raw projection, remaining96 raw projection.

## Tests

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_phase10_causal_rate_distortion.py
```

Full suite:

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Budget accounting

Canonical accounting is in `research/phase10/causal_rate_distortion/GPU_BUDGET.json`. Initial alpha intermediate runs use conservative reconstructed wall 25 s each because valid GPU captures completed before a CPU-side CSV serialization error; no extra GPU rerun was used for accounting.
