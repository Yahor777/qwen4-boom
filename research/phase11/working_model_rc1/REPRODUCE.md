# Phase 11 — REPRODUCE

## Environment

- repository branch: `devin/phase11-working-model-rc1`
- controlled runtime binary: `/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity`
- GPU used only for causal interaction runs: NVIDIA Tesla T4
- no full BF16 checkpoint download

## Causal interaction screen

Pre-registration:

- `research/phase11/working_model_rc1/EVAL_PROTOCOL.md`
- `research/phase11/working_model_rc1/GPU_ACCOUNTING.json`

Run:

```bash
PYTHONPATH=src python3 experiments/phase11/working_model_rc1/run_causal_interactions.py
```

Reuse without GPU requires fingerprint-valid captures:

```bash
PYTHONPATH=src python3 experiments/phase11/working_model_rc1/run_causal_interactions.py --skip-gpu
```

Outputs:

- `results/phase11/working_model_rc1/QUALITY_MATRIX.csv`
- `results/phase11/working_model_rc1/CAUSAL_INTERACTIONS.csv`
- `results/phase11/working_model_rc1/CAUSAL_INTERACTION_SUMMARY.json`

The script reuses Phase8 exact/native and actual-QMoE captures only after corpus/residual/chunk fingerprint checks. Fresh direction-style captures are staged and replace prior outputs only after successful completion.

## Tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Interpretation boundary

Tesla T4 measurements are not RX570 evidence. Teacher-forced isolated replacement is not integrated codec validation or autoregressive generation validation. The Phase6 interaction corpus has domain/chunk sharing; use independent-domain evaluation once a real integrated artifact exists.
