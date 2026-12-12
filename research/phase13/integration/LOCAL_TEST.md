# Phase13 local test — Ryzen 5600 / RX570 target

Все команды diagnostic, не release. Не использовать mock/fake weights. Для benchmark считаются только accepted output tokens; rejected draft tokens не являются output.

## 1. Скачать compact diagnostic profile

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
```

Ожидаемый полный размер четырёх файлов: **22,415,513,376 bytes**. SHA256 уже зашит в `download.ps1`/`pack.ps1`.

## 2. Собрать patched runtime

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Clean
```

Скрипт собирает pinned llama.cpp master `39e0748777b8a47d1cf513f5f094fe7fc27f62df` + local DFlash2 capture backport. Не заменять на unpatched upstream master: PR33695 ещё не merged и metadata fallback нужен для этого draft.

## 3. Baseline/speculative benchmark, 3 repeats, 8K

Подставьте фактические пути, если `download.ps1` использовал другой `Destination`:

```powershell
powershell -ExecutionPolicy Bypass -File .\benchmark.ps1 `
  -TargetModel "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" `
  -DraftModel "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" `
  -Mmproj "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf" `
  -ContextSize 8192 `
  -Threads 6 `
  -Runs 3 `
  -MaxTokens 128 `
  -DraftWidth 2 `
  -GpuLayers 99 `
  -DraftGpuLayers 99
```

Повторить с `-DraftWidth 1`, `4`, `8` и при возможности `-ContextSize 2048,32768` через отдельные output dirs. Возвращаемые артефакты: `benchmark_runs.csv`, `benchmark_summary.json`, `generation_outputs.json`, server logs.

Обязательно проверить `greedy_equivalence.status`. На Agent1 VM он FAIL; если локально PASS/FAIL отличается, сохранить logs и exact versions.

## 4. Strict exactness probe

```powershell
python .\runtime\rc1\tools\spec_exactness_probe.py `
  --server-exe <path-to>\llama-server.exe `
  --target-model "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" `
  --draft-model "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" `
  --output-dir .\exactness-dflash `
  --widths 1,2,4,8 `
  --max-tokens 64 `
  --repeats 3 `
  --reasoning-effort xhigh `
  --prompt "Explain quantization in one short paragraph." `
  --prompt "Write a one-line Python function that returns the square of x."
```

Exit 0 означает exact equality; exit 2 — FAIL. Дополнительно полезно прогнать `--spec-type draft-mtp` без `--draft-model` как native control.

## 5. Vision smoke

```powershell
python .\runtime\rc1\tools\vision_smoke.py `
  --server-exe <path-to>\llama-server.exe `
  --target-model "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" `
  --mmproj "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf" `
  --image .\research\phase13\integration\raw\vision-test.png `
  --output-dir .\vision-smoke
```

Это smoke test mmproj path, не vision quality benchmark.

## 6. RX570 kernel harness

```powershell
powershell -ExecutionPolicy Bypass -File .\runtime\rc1\LOCAL_KERNEL_COMPARISON_PHASE13.ps1 -SweepBatches
```

Перед release необходимы routed random/ordered IDs, unique experts 1/4/8/16/32/64, batch1/2/4/8, cold/warm p50/p95, transfers/barriers/wall time, upstream GGML/Vulkan comparison и CPU AVX2 fallback including transfers. Текущий harness пишет BLOCKED rows там, где fused chain/upstream bridge ещё не реализованы; это не measurements.

## 7. Compact diagnostic pack

```powershell
powershell -ExecutionPolicy Bypass -File .\pack.ps1 -PleMaxRows 1024 -MoeLayers 10 -MoeExperts 0,7 -MoeBits 4
```

Создаются только bounded diagnostic PLENC1/MQE1 slices из real GGUF tensors. Полный PVQ17 conversion на Agent1 VM оценён >16 hours и всё равно quality NO-GO; не использовать эти файлы как replacement runtime weights.

## Что вернуть Agent1/Agent4

- все `benchmark_summary.json`, `benchmark_runs.csv`, `generation_outputs.json`;
- exactness `SPEC_EXACTNESS.json` и server logs;
- kernel output CSV/JSON полностью, включая failed rows;
- `PACK_MANIFEST.json`;
- RAM/VRAM peak measurements и версии драйверов/Vulkan.
