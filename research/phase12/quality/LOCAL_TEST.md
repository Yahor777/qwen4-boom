# Phase 12 — LOCAL_TEST

Production local test отсутствует: **нет packed quality-approved compressed model**. Нельзя давать пользователю release instructions или claim <=10GB.

## Что можно запустить только как controlled diagnostic

Требуются внешние локальные artifacts, которые не коммитятся:

- IQ3_XXS core shard: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- BF16 PLE shard: `Qwen4-35B-A3B-ngram-BF16.gguf`
- patched research `llama.cpp` из `experiments/phase12/quality/llama_cpp_phase12_research.patch`

Физический размер controlled surrogate около **56.5GB**, поэтому он не соответствует цели <=10GB. На Tesla T4 generation diagnostic дал около **12 tok/s**, что не является RX570/Vulkan evidence.

Пример diagnostic command:

```bash
llama-cli \
  -m /path/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple /path/Qwen4-35B-A3B-ngram-BF16.gguf \
  -ngl 99 -cmoe -c 512 -b 512 -t 4 -tb 4 \
  --seed 20261210 --reasoning off \
  -p 'Write a Python function that returns the nth Fibonacci number, then explain it briefly.' \
  -n 96 --no-display-prompt
```

Для joint compressed diagnostic добавляются research env vars из `experiments/phase12/quality/run_consecutive_capture.py`. Это runtime simulation через custom hooks, а не packed model.

## RX570 target

Нет валидного RX570 test. T4 результаты нельзя экстраполировать на Polaris/Vulkan. До появления packed artifact и quality-approved candidate локальный пользовательский test считается **BLOCKED/UNVERIFIED**.
