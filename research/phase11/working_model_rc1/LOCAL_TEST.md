# Phase 11 RC1 — локальный запуск на Ryzen 5600 + RX570

## Важная граница

Эти команды проверяют **реальный upstream DFlash2 runtime** с реальными опубликованными GGUF. Это не финальный compressed RC1: reference target UD-IQ1_S занимает примерно 21.27 decimal GB и поэтому не доказывает ≤10GB. Финальный compressed target всё ещё blocked, потому что quality-passed compressed experts/PLE отсутствуют.

Никакие mock weights не используются. После скачивания файлов inference выполняется локально; интернет во время inference не нужен.

## 1. Требования

- Windows 10/11, PowerShell 5.1+ или PowerShell 7;
- git;
- CMake;
- Vulkan SDK или хотя бы `glslangValidator` и Vulkan loader/driver для microbenchmark;
- Python 3 для benchmark driver;
- достаточно свободного места: reference target около 21.27GB + draft 240–801MB + build artifacts.

## 2. Сборка upstream runtime

Из корня репозитория:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

Скрипт:

- клонирует `ggml-org/llama.cpp` в `%USERPROFILE%\qwen4-boom-llama.cpp`;
- fetch/pulls PR33695 и закрепляет SHA `a659fb2e6456dc0390f723425e8516f10fdd5a1f`;
- собирает `llama-cli` и `llama-server` с `GGML_VULKAN=ON`;
- отказывает, если checkout содержит локальные изменения;
- не изменяет `main` этого репозитория.

PowerShell helper использует `$CommandArgs`, а не automatic variable `$Args`; предыдущая ошибка `$Args` исправлена.

## 3. Скачать реальные reference artifacts

Пример с Hugging Face CLI:

```powershell
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF `
  --include "UD-IQ1_S/*" `
  --local-dir .\models\qwen4-target

huggingface-cli download gufo-org/Qwen4-35B-A3B-DFlash2-GGUF `
  Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf `
  --local-dir .\models\dflash2
```

Ожидаемые SHA256:

| file | sha256 |
|---|---|
| target shard1 | `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee` |
| target shard2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| DFlash2 Q4_K_M | `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac` |
| DFlash2 Q8_0 alternative | `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a` |
| DFlash2 BF16 alternative | `f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b` |

`run.ps1` и `benchmark.ps1` автоматически проверяют эти хеши для известных reference файлов. Для другого target/draft передайте `-TargetExpectedSha256`/`-DraftExpectedSha256` или осознанно используйте `-SkipHashCheck`.

## 4. Проверить generation с DFlash2

```powershell
.\run.ps1 `
  -TargetModel '.\models\qwen4-target\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf' `
  -DraftModel '.\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf' `
  -ContextSize 8192 `
  -Threads 6 `
  -DraftWidth 8 `
  -MaxTokens 128 `
  -LogPath '.\logs\dflash2-generation.log'
```

Успех означает только `MODEL_GENERATES` для **reference runtime + reference GGUF**, не compressed RC1.

Если появится ошибка Vulkan/memory, повторите с частичным offload, например `-GpuLayers 20 -DraftGpuLayers 99`, или CPU-only `-GpuLayers 0 -DraftGpuLayers 0`. CPU-only будет медленным, но помогает отделить Vulkan failure от model/runtime failure.

## 5. Benchmark accepted output tokens/s

```powershell
.\benchmark.ps1 `
  -TargetModel '.\models\qwen4-target\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf' `
  -DraftModel '.\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf' `
  -OutputDir '.\benchmarks\rc1-reference' `
  -Runs 3 `
  -MaxTokens 128 `
  -ContextSize 8192 `
  -Threads 6
```

Outputs:

- `benchmark_runs.csv` — per-run wall time, TTFT, prompt/eval timings, completion tokens, draft acceptance metrics, client-visible output-event p50/p95;
- `benchmark_summary.json` — median accepted-output tok/s, RSS if `psutil` installed, greedy equivalence status;
- `generation_outputs.json` — exact generated texts for baseline/speculative comparison;
- `server_baseline.log` и `server_speculative.log` — полные server logs.

Метрика `completion_tokens_accepted_output` не включает rejected draft tokens. Они записаны отдельно как `draft_tokens_proposed_not_output` и не считаются generated output.

Проверка greedy equivalence в harness — exact text equality для fixed greedy prompts. Это сильнее практической проверки output text, но слабее logits-level numerical equivalence; logits-level test всё ещё отсутствует. `client_output_event_p50/p95` — latency между SSE output events, а не прямой internal kernel/step trace.

## 6. Vulkan INT4 microbenchmark

```powershell
.\runtime\rc1\LOCAL_MICROBENCH.ps1 -Iterations 20
```

Скрипт собирает `vulkan_int4_bench`, компилирует shaders и измеряет:

- q4p20 tiled portable shader;
- q4p20 wave64 subgroup shader;
- exact ggml q4_0 tiled control shader;
- width512 up shape `512x2048` и down shape `2048x512`;
- batch 1/2/4/8;
- random non-unit scales и padding masking через CPU-reference validation в benchmark executable.

`PASS` в CSV — measurement на том GPU, где запущен script. `BLOCKED` — не measurement. Результат на VM или другом GPU нельзя переносить на RX570.

## 7. Проверка fail-closed pipeline/bundle без весов

Format-level tests используют только tiny synthetic byte files и не являются моделью:

```bash
python3 -m pytest -q runtime/rc1/tests experiments/phase11/working_model_rc1/test_phase11_kernels.py
```

Когда появятся реальные compressed artifacts:

```bash
python3 runtime/rc1/tools/rc1_pipeline.py \
  --output-dir build/rc1 \
  --core /path/core.bin --core-codec rc1.core.v1 \
  --experts /path/experts.bin --experts-codec rc1.qmoe.v1 \
  --ple /path/ple.bin --ple-codec rc1.ple.v1 \
  --vision /path/vision.bin --vision-codec rc1.vision.v1 \
  --draft /path/draft.gguf --draft-codec gguf.dflash2.q4km

python3 runtime/rc1/tools/rc1_bundle.py build build/rc1/bundle_spec.json build/rc1/model.qbmrc1
python3 runtime/rc1/tools/rc1_bundle.py validate build/rc1/model.qbmrc1 build/rc1/model.qbmrc1.manifest.json
```

Pipeline остановится с nonzero exit, если обязательные компоненты отсутствуют или hash mismatch. Он не подставляет заглушки.
