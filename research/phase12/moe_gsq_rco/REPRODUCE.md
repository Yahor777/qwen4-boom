# Phase 12 reproduction

CPU-only. Полный GGUF не скачивается: extraction использует HTTP range requests —
только header + нужные тензоры (~270MB на слой вместо 13.4GB).

## Extraction + dequantization

```bash
# metadata + tensor bytes одного слоя (пример: layer 10, IQ2_S build)
python3 experiments/phase12/gsq_extract/gguf_remote.py \
  "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" \
  /tmp/p12/iq2s blk.10.ffn_gate_exps.weight blk.10.ffn_up_exps.weight blk.10.ffn_down_exps.weight

# dequant через ggml kernels (точные типы из extract_index.json)
g++ -O2 -o experiments/phase12/gsq_extract/dequant experiments/phase12/gsq_extract/dequant.cpp \
  -I<llama.cpp>/ggml/include -L<llama.cpp build>/bin -lggml-base -lggml -lggml-cpu \
  -Wl,-rpath,<llama.cpp build>/bin
experiments/phase12/gsq_extract/dequant 17 268435456 blk.10.ffn_gate_exps.weight.qraw blk.10.ffn_gate_exps.weight.f32
```

Orientation validated: corr(dequant, BF16 reference) = 0.949 direct vs 0.0006 transposed.
Byte sizes сверены с GGML block structs (IQ2_XS 74B/256el, IQ3_S 110B/256el, IQ1_M 56B/256el).

## Measurements

```bash
# functional quality of quantized builds (canonical capture, doc/chunk-safe splits)
PYTHONPATH=src:. python3 experiments/phase12/moe_quality/run_phase12_quant_eval.py \
  --quant-dirs "IQ2_S=/tmp/p12/iq2s,IQ3_XXS=/tmp/p12/iq3xxs" --outdir results/phase12/moe_quality

# prune-on-quant rate-distortion
PYTHONPATH=src:. python3 experiments/phase12/moe_quality/run_phase12_prune_pareto.py \
  --quant-dir /tmp/p12/iq2s --build IQ2_S --ks 224,192,160 \
  --selections frequency,influence,domain --outdir results/phase12/moe_quality
```

RCO allocation files: tensor-allocation/*.rco-allocation.txt в HF repo (small text).
