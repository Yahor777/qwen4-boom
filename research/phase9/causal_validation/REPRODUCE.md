# Reproduce Phase 9 causal validation

## Prerequisites

Не скачивать полный BF16 checkpoint. Нужны уже использованные local artifacts:

- core GGUF: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- BF16 PLE: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
- Phase7/8 captured tensors under `/home/ubuntu/data/phase7_actual` and `/home/ubuntu/data/phase8_reference`
- tokenizer: `/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json`

Core sha256: `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`  
PLE sha256: `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`

## llama.cpp research instrumentation

Base commit: `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`.

Patch exported at:

- `experiments/phase9/causal_validation/llama_cpp_research.patch`
- sha256 `8f70557335e34a35439df6f30889dcae92c5eb0e5a511880255750e03041af7f`

Example:

```bash
cd /home/ubuntu/repos/llama.cpp
git checkout 8b8662c3707ca0b23bfb8ff69096d34e089e8b3d
git apply /home/ubuntu/repos/qwen4-boom/experiments/phase9/causal_validation/llama_cpp_research.patch
cmake --build build-cuda --target llama-perplexity llama-imatrix llama-cli -j8
```

Do not upstream this research patch.

## Commands

From repo root:

```bash
# Priority 0: reference integrity; first run uses GPU, later audit can reuse capture
python3 experiments/phase9/causal_validation/run_reference_integrity.py
python3 experiments/phase9/causal_validation/run_reference_integrity.py --skip-gpu

# Priority 1: direct paired BF16/native-IQ3 comparison
python3 experiments/phase9/causal_validation/run_bf16_replacement_comparison.py

# Priority 3: exact/quantized K/V matrix
python3 experiments/phase9/causal_validation/run_ple_causal_ablations.py

# Gate capture requires the two llama-perplexity commands embedded in the Phase9 session log;
# then compact capture parses /home/ubuntu/data/phase9_causal/gate/*.f32.

# downstream layer11 router captures
python3 experiments/phase9/causal_validation/capture_causal_router_changes.py

# compact capture and internal key/value metrics
python3 experiments/phase9/causal_validation/build_compact_capture.py

# tail prediction
python3 experiments/phase9/causal_validation/run_tail_prediction.py

# bounded paired generation diagnostic
python3 experiments/phase9/causal_validation/run_generation_diagnostic.py
```

For repeated analysis without GPU where supported, scripts reuse existing `/home/ubuntu/data/phase9_causal` captures. Do not run concurrent codec measurements against shared mutable state.

## Outputs

Primary committed outputs:

- `results/phase9/causal_validation/REFERENCE_INTEGRITY.json`
- `results/phase9/causal_validation/BOUNDARY_NLL_AUDIT.csv`
- `results/phase9/causal_validation/BF16_REPLACEMENT_COMPARISON.csv`
- `results/phase9/causal_validation/PLE_CAUSAL_ABLATIONS.csv`
- `results/phase9/causal_validation/PLE_INTERNAL_METRICS.csv`
- `results/phase9/causal_validation/PLE_GATE_METRICS.json`
- `results/phase9/causal_validation/CAUSAL_ROUTER_CHANGES.csv/.npz`
- `results/phase9/causal_validation/TAIL_PREDICTION.csv`
- `results/phase9/causal_validation/GENERATION_DIAGNOSTICS.csv`
- `results/phase9/causal_validation/compact_capture/*.npz`
- `results/phase9/causal_validation/compact_capture/CAPTURE_MANIFEST.json`

Narrative deliverables:

- `research/phase9/causal_validation/PLAN.md`
- `research/phase9/causal_validation/GPU_PLAN.json`
- `research/phase9/causal_validation/AGENT1_HANDOFF.md`
- `research/phase9/causal_validation/AGENT2_HANDOFF.md`
- `research/phase9/causal_validation/AGENT3_HANDOFF.md`
- `research/phase9/causal_validation/DECISION.md`

## Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_phase9_causal_validation.py -q
PYTHONPATH=src python3 -m pytest -q
```

## Evidence boundaries

- All quality results are controlled IQ3-core surrogate measurements unless explicitly marked otherwise.
- Expert replacement is isolated teacher-forced intervention, not integrated autoregressive codec validation.
- PLE causal K/V arms are diagnostic oracles, not deployable storage formats.
- Tesla T4 runtime measurements are not RX570 evidence.
