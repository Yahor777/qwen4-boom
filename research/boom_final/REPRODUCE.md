# REPRODUCE — Qwen4-Boom FINAL candidate

Статус: **PARTIAL / NO RELEASE GO**. Это воспроизводимый лучший функциональный GGUF-кандидат на текущий момент, не доказанное выполнение strict gates.

## Что скачивается

Одна модельная связка (не все конкуренты):

- `KarLexAI/Qwen4-35B-A3B-GGUF@d92d79d5bcbe5028d3f296d3abb23cb4aaa572dd`
- text: `Qwen4-35B-A3B-KLX-IQ1_S.gguf`, 19,293,410,912 bytes, SHA256 `ab5ce4cde336e368eb4f28ee9193cc45b2f0c542ea15120e9429e93c660a8794`
- vision: `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, 614,194,528 bytes, SHA256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- payload: **19,907,605,440 bytes**, headroom до decimal 20GB: **92,394,560 bytes**
- license: Apache-2.0 metadata в KarLex/Qwen repos; проверьте upstream notices перед redistribution. Скрипт скачивает напрямую у publisher и не перепаковывает text weights.

Runtime: stock `ggml-org/llama.cpp` commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, без DFlash/MTP patch.

## Windows install

Требования: Windows PowerShell, Git, CMake, MSVC/Build Tools, Python 3, Vulkan SDK для RX570 build.

```powershell
git clone --branch devin/boom-final-gpu --single-branch https://github.com/Yahor777/qwen4-boom.git
cd qwen4-boom
python -m pip install --user "huggingface_hub[cli]"
powershell -ExecutionPolicy Bypass -File .\build.ps1
powershell -ExecutionPolicy Bypass -File .\download.ps1
```

`download.ps1` проверяет exact size+SHA256, делает deterministic Q8 quantization BF16 mmproj локально и по умолчанию удаляет BF16 source. Ожидаемый transient peak — около 21GB плюс build/scratch; final model payload — 19.9076GB. Не запускайте при нехватке свободного места.

## Windows start

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Endpoint: `http://127.0.0.1:9940/v1/chat/completions`. Для CPU fallback:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 -CpuOnly
```

## Smoke

```powershell
powershell -ExecutionPolicy Bypass -File .\smoke.ps1
```

Проверяет real localhost API text/code/RU/PL и vision smoke. Это не quality benchmark.

## Validation

```powershell
powershell -ExecutionPolicy Bypass -File .\validate_strict_rx570.ps1
```

Пишет `qwen4-boom-strict-validation\VALIDATION_REPORT.json`. Текущий validator честно оставляет RAM2/VRAM3/CPU2/SSD100 и quality/context/Pareto gates `UNVERIFIED`, если строгая телеметрия не реализована или не измерена.

## Linux research reproduction

PowerShell scripts syntax-tested через PowerShell на Linux; `download.ps1 -VerifyOnly` и `smoke.ps1 -CpuOnly` выполнены успешно на Linux research VM. Это не Windows/RX570 evidence.

Cgroup strict-cap diagnostic harness:

```bash
python3 runtime/boom_final/tools/capped_llama_benchmark.py \
  --server-exe /path/to/llama-server \
  --model /path/to/Qwen4-35B-A3B-KLX-IQ1_S.gguf \
  --output-dir results/boom_final/capped_cpu \
  --threads 2 --cpus 0-1 --memory-max 2147483648 \
  --io-bps 100000000 --context 2048 --parallel 1 \
  --gpu-layers 0 --max-tokens 8 --cold-cache
```

Он создаёт transient systemd scope с `memory.max`, `io.max`, `AllowedCPUs` и пишет `CAPPED_BENCHMARK.json` + `CAPPED_MEMORY_TRACE.csv`.
