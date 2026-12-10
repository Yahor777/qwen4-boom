# Phase12 local test — ALPHA diagnostic, не финальный релиз

Эти команды запускают реальные external GGUF веса через patched upstream `llama.cpp`. Они проверяют end-to-end runtime integration, но **не являются доказательством final compressed Qwen4-Boom ≤10GB**.

## 1. Требования

- Windows PowerShell, Git, CMake, Python 3, Vulkan SDK/toolchain with `glslc` for llama.cpp `GGML_VULKAN=ON`; `glslangValidator` for the standalone kernel microbenchmarks.
- `hf` или `huggingface-cli` в PATH.
- Достаточно диска: выбранный quality-reference профиль занимает `58,203,137,920` bytes до temporary/runtime файлов. `download.ps1` tries hardlinks for the isolated runtime split layout; если hardlink недоступен и используется copy, shard1+PLE могут временно занять дополнительное место.
- Для RX570: реальный Polaris/Vulkan driver. CUDA/RTX/Strix Halo результаты нельзя называть RX570 evidence.

`glslangValidator` недостаточен для upstream Vulkan build: current CMake ищет `glslc`. На authoring VM CPU compile passed, но Vulkan compile остановлен именно на missing `glslc` после установки SPIRV-Headers; это environment prerequisite, не code failure.

## 2. Сборка patched upstream runtime

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Clean
```

Что делает script:

- checkout pinned llama.cpp master `39e0748777b8a47d1cf513f5f094fe7fc27f62df`;
- применяет local backport `experiments/phase12/integration/patches/llama-master-39e074877-dflash2-backport.patch`;
- собирает `llama-cli` и `llama-server` с `GGML_VULKAN=ON`.

Важно: master уже содержит lazy tensor mode и MoE cache flags, но сам по себе не содержит корректный Qwen4 `attn_mix` capture path из PR33695. Поэтому patch обязателен. Patch не является upstream contribution.

## 3. Скачивание verified alpha candidate

Рекомендуемый quality-first diagnostic:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16
```

Он скачивает и проверяет SHA256:

- ISTA GSQ-RCO IQ3_XXS shard1;
- original BF16 PLE/ngram table, hard-linked/copied beside a shard1 hardlink/copy in the isolated `runtime-bf16-ple` split layout;
- ISTA BF16 mmproj;
- official-style DFlash2 BF16 reference GGUF from `gufo-org`.

Alternative меньше по размеру, но quality delta PLE/quantization не подтверждён:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_standard_gsq_iq3xxs_q8ple_dflash2
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_standard_gsq_iq3xxs_dflash2
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
```

Ни один профиль нельзя называть собственной компрессией Qwen4-Boom или final release.

## 4. Первый text generation smoke test

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 `
  -TargetModel "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\runtime-bf16-ple\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  -DraftModel "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-BF16.gguf" `
  -Mmproj "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\mmproj-Qwen4-35B-A3B-BF16.gguf" `
  -ContextSize 8192 `
  -Threads 6 `
  -DraftWidth 8 `
  -MoeCacheMiB 2048 `
  -MaxTokens 128 `
  -LogPath ".\logs\alpha-quality-generation.log"
```

Pass criteria:

- model loads both shards;
- log содержит real generated text;
- log shows DFlash2 speculative path rather than silent fallback;
- нет error про missing feature capture / `dflash.target.feature_source`;
- этот log затем копируется в benchmark/evidence bundle.

Если RX570 memory insufficient, повторить ограниченный diagnostic с `-MoeCacheMiB 1024`, затем `512`, записывая каждый результат отдельно. Не смешивать результаты разных cache sizes.

## 5. Vision smoke test

Нужен локальный реальный image, например `.\test-image.png`:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 `
  -TargetModel "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\runtime-bf16-ple\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  -DraftModel "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-BF16.gguf" `
  -Mmproj "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\mmproj-Qwen4-35B-A3B-BF16.gguf" `
  -Image ".\test-image.png" `
  -Prompt "Describe the image in detail." `
  -ContextSize 8192 `
  -Threads 6 `
  -MoeCacheMiB 2048 `
  -MaxTokens 96 `
  -LogPath ".\logs\alpha-quality-vision.log"
```

Text-only answer без загруженного image не считается vision proof.

## 6. Benchmark accepted tokens/s

Минимум 3 runs, один context за invocation:

```powershell
foreach ($spec in @(@{Ctx=2048; Repeat=64}, @{Ctx=8192; Repeat=256}, @{Ctx=32768; Repeat=1024})) {
  powershell -ExecutionPolicy Bypass -File .\benchmark.ps1 `
    -TargetModel "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\runtime-bf16-ple\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
    -DraftModel "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-BF16.gguf" `
    -Mmproj "$env:USERPROFILE\qwen4-boom-models\ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF\mmproj-Qwen4-35B-A3B-BF16.gguf" `
    -OutputDir ".\phase12-benchmark-$($spec.Ctx)" `
    -Runs 3 `
    -MaxTokens 128 `
    -ContextSize $spec.Ctx `
    -PromptRepeat $spec.Repeat `
    -Threads 6 `
    -DraftWidth 8 `
    -MoeCacheMiB 2048
}
```

Обязательно сохранить из каждого output dir:

- `benchmark_summary.json`;
- `benchmark_runs.csv`;
- `generation_outputs.json`;
- `server_baseline.log`;
- `server_speculative.log`.

Harness считает только completion/accepted output tokens. Rejected draft tokens не считаются output throughput. `PromptRepeat` нужен для long-context performance input: это performance prompt, не long-context quality evaluation; фактический `prompt_tokens` в CSV/JSON authoritative, а repeat counts выше являются starting point. `peak_vram_bytes` в текущем harness может быть `null`; нельзя заменять его выдуманным числом. Если доступен vendor tool для AMD VRAM, записывать его output отдельно с command и timestamp.

## 7. Matched kernel comparison

```powershell
powershell -ExecutionPolicy Bypass -File .\runtime\rc1\LOCAL_KERNEL_COMPARISON.ps1 `
  -Iterations 20 `
  -Batch 4 `
  -ExpertReplicas 1,64 `
  -OutDir ".\phase12-kernel-comparison"
```

Сравнение одинаково по host, input generation, tensor shapes, batch и working set для:

- old Phase9 naive row-per-thread q4_0 shader;
- Phase11 tiled q4_0 shader;
- q4p20 tiled/wave64 experimental layout как separate layout comparison.

Rows `BLOCKED`/`UNKNOWN` не являются measurements. Для upstream ggml Vulkan comparison отдельно нужен llama.cpp-side benchmark; нельзя экстраполировать custom microbenchmark на full model.

## 8. Что вернуть в проект

Архив/каталог с:

1. `qwen4-boom-build-info.json`;
2. generation logs;
3. benchmark output dirs for 2K/8K/32K;
4. `phase12-kernel-comparison\KERNEL_COMPARISON.csv`;
5. exact GPU name, driver, OS, Vulkan version;
6. RAM/VRAM measurement method and raw output;
7. любые failure logs без ручного редактирования.
