# GPU handoff для продолжения FINAL GPU MISSION

Этот файл — оперативное состояние на момент перехода к Tesla T4. Он не заменяет FINAL GPU MISSION и не смягчает ограничения.

## Неизменные ограничения

- Только производная Qwen4-35B-A3B; никакой смены архитектуры, student/API-модели или другой малой модели.
- Не фабриковать результаты. T4 не является RX570: все T4-числа подписывать как CUDA/T4 research evidence, а не как целевой Windows/RX570 gate.
- Не использовать дополнительные платные ресурсы. Tesla T4 запускается только как встроенное устройство сессии `devices={"gpus":[{"type":"T4"}]}`.
- Не коммитить веса, scratch, секреты или крупные GGUF в git.
- Не merge main.

## Что уже зафиксировано в ветке `devin/boom-final-gpu`

1. Выбран практический fallback-кандидат:
   - `KarLexAI/Qwen4-35B-A3B-GGUF` revision `d92d79d5bcbe5028d3f296d3abb23cb4aaa572dd`
   - текст: `Qwen4-35B-A3B-KLX-IQ1_S.gguf`
   - SHA256 `ab5ce4cde336e368eb4f28ee9193cc45b2f0c542ea15120e9429e93c660a8794`
   - размер `19,293,410,912` bytes
   - vision: локально полученный `mmproj-Qwen4-35B-A3B-Q8_0.gguf`
   - SHA256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
   - размер `614,194,528` bytes
   - итоговый payload `19,907,605,440` bytes, headroom до десятичных 20GB `92,394,560` bytes.
2. Q8 mmproj получен из `mmproj-Qwen4-35B-A3B-BF16.gguf` SHA256 `1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab` через stock `llama-quantize` на pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. Команда воспроизводима; 27 `ffn_down` tensors падают в F16 из-за `ncols=4304`.
3. В `results/boom_final/MEASUREMENT_INDEX.json` записаны измеренные CPU/Linux smoke/bench результаты и их boundaries. CPU — только диагностика.
4. В `runtime/boom_final/ready_profile.json` статус честно `PARTIAL_VALIDATED_CANDIDATE_NOT_RELEASE_GO`.
5. `build.ps1`, `download.ps1`, `start.ps1`, `smoke.ps1`, `bench.ps1`, `benchmark.ps1`, `bench_parallel.ps1` переписаны/обновлены под финальный кандидат. Их нужно syntax-test и runtime-test; это ещё не complete validation.

## GPU-приоритет

Первое действие в GPU-сессии:

```bash
nvidia-smi
python3 - <<'PY'
import torch
print('torch_cuda_available', torch.cuda.is_available())
print('torch_cuda_device_count', torch.cuda.device_count())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
    x=torch.randn(4096,4096,device='cuda',dtype=torch.float32)
    y=x@x
    torch.cuda.synchronize()
    print('cuda_matmul_checksum', float(y.sum().item()))
PY
```

Если установленный PyTorch CPU-only, поставить CUDA-enabled torch только в пользовательское окружение/venv и зафиксировать точную команду. После этого проверить LAMQ CUDA runtime, а не продолжать только CPU-исследования.

## LAMQ primary/reference track

Локально в предыдущей VM были скачаны:

- mobile LAMQ `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB` revision `74eb1fbbc840858eb35ba496d12994561431c2fc`
- LAMQ vision `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision` revision `36c564cb898919db32160ede13451944d0e1500b`
- LookAtMyQuant pinned commit `42cd33945fe88e9908b16f2dfe5f41d025f16cb0`

Эти файлы не попадают в git. В новой GPU VM их нужно скачать заново. Не скачивать несколько полных копий одновременно без необходимости. Команды:

```bash
git clone https://github.com/shinmegamiboson/LookAtMyQuant.git /home/ubuntu/repos/lookatmyquant
cd /home/ubuntu/repos/lookatmyquant && git checkout 42cd33945fe88e9908b16f2dfe5f41d025f16cb0
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB --revision 74eb1fbbc840858eb35ba496d12994561431c2fc --local-dir /home/ubuntu/models/qwen4boom-mobile
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision --revision 36c564cb898919db32160ede13451944d0e1500b --local-dir /home/ubuntu/models/qwen4boom-vision
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp --revision 7cf7f0d15112f5cad4490372b5d62bc2093420af --local-dir /home/ubuntu/models/qwen4boom-mtp
```

На старой CPU-only VM LAMQ CPU fallback не выдал первый токен примерно за 3 минуты при ~2200% CPU. Это не CUDA-вывод; CUDA нужно измерить отдельно.

## llama.cpp CUDA track

Pinned commit: `59b716523f1ba73be12a9f0f51eb4c072b7fa523`.

На GPU VM собрать CUDA вариант отдельно от CPU build:

```bash
cmake -S /home/ubuntu/repos/llama.cpp -B /home/ubuntu/build-llama-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build /home/ubuntu/build-llama-cuda --parallel 16 --target llama-cli llama-server llama-quantize llama-bench
```

Затем измерить KarLex на T4 с честной подписью `CUDA/T4 research evidence`. Начальная команда:

```bash
/usr/bin/time -v /home/ubuntu/build-llama-cuda/bin/llama-bench \
  -m /home/ubuntu/models/karlex/Qwen4-35B-A3B-KLX-IQ1_S.gguf \
  -ngl 99 -cmoe --moe-cache-mib 1536 -t 6 -p 128 -n 64
```

Важно: `-cmoe --moe-cache-mib` требует GPU backend. На CPU-only он падает с `MoE cache requires a GPU backend`; это уже измерено и не является неожиданностью.

## Следующие необходимые циклы

1. Подтвердить CUDA через `nvidia-smi`, `torch.cuda.is_available()` и real CUDA matmul.
2. Зафиксировать exact driver/CUDA/PyTorch версии в `results/boom_final/gpu_preflight.json`.
3. Запустить LAMQ mobile CUDA no-MTP smoke; затем native MTP exactness и speed. Отдельно считать accepted output tokens, не rejected drafts.
4. Сравнить LAMQ mobile/vision packing с 20GB cap. Если compressed embedding не нужен или нужен, доказать размером и runtime loading, не теорией.
5. Запустить KarLex CUDA/Vulkan relevant measurements. T4 CUDA не доказывает RX570 Vulkan, но позволяет проверить correctness, MoE cache, memory streaming, concurrency и относительную производительность.
6. Исправить и проверить PowerShell scripts на Windows-target logic; Linux validation не заменяет Windows/RX570 gates.
7. Все сырые логи коммитить в `results/boom_final/` маленькими текстовыми файлами, без весов.

## Компромисс кандидата

KarLex — не идеальный primary LAMQ route, но это единственный на текущий момент реально работающий stock-llama.cpp/Windows-compatible fallback, который после Q8 mmproj вписывается в decimal 20GB. Его нельзя объявлять RELEASE_GO: качество original parity, speed/RAM/VRAM, concurrency и long context не доказаны локально.
