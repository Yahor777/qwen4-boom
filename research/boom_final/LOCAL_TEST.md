# LOCAL_TEST — что именно проверять на пользовательской Windows/RX570

Статус: инструкции для целевой локальной проверки; текущие результаты в репозитории являются Linux CPU или CUDA/T4 research evidence, если явно не сказано иначе.

## Быстрый путь

```powershell
git clone --branch devin/boom-final-gpu --single-branch https://github.com/Yahor777/qwen4-boom.git
cd qwen4-boom
python -m pip install --user "huggingface_hub[cli]"
powershell -ExecutionPolicy Bypass -File .\build.ps1
powershell -ExecutionPolicy Bypass -File .\download.ps1
powershell -ExecutionPolicy Bypass -File .\validate_strict_rx570.ps1
```

Отчёт: `qwen4-boom-strict-validation\VALIDATION_REPORT.json`.

## Ручной запуск

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Пример API:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:9940/v1/chat/completions -Method Post -ContentType 'application/json' -Body (@{
  messages=@(@{role='user';content='Write a one-line Python function that returns x squared.'})
  temperature=0; max_tokens=32; stream=$false
} | ConvertTo-Json -Depth 5)
```

## Что считается доказательством

- MODEL_SIZE20: exact bytes из manifest.
- RUNNABLE: реальный offline localhost response text/code/math/RU/PL/EN + image.
- SPEED: только accepted output tokens/s на RX570/Vulkan, не T4 и не draft tokens.
- PARALLEL: barrier-launched independent requests + active slot trace; HTTP queue alone недостаточна.
- RAM/VRAM/CPU/SSD: только joint measurement under caps; один RSS/nvidia-smi sample недостаточен.
- QUALITY: fixed suite vs original/competitors с paired uncertainty; publisher claims не считаются local reproduction.

## Известные незакрытые ограничения validator

Текущий `validate_strict_rx570.ps1` автоматизирует size/smoke/benchmark/parallel harness, но пока не выполняет полную ETW/working-set/GPU-budget/IO-throttle атрибуцию. Поэтому strict resource gates остаются `UNVERIFIED`, если не будут измерены отдельным hardened profiler. Не интерпретируйте отсутствие FAIL как PASS.
