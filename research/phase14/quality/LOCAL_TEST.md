# Phase14 — Boom-Ready baseline (usable now, not final Boom-10G)

**Рекомендуемый immediate profile:** `alpha_compact_reference_ud_iq1s_dflash2` из Agent1 PR51 commit `0d7040c63a23513723d640057232d45542f6b4d8`.

Это **working diagnostic/Ready baseline**, не final compressed model:

- complete download: **22,415,513,376 bytes** — `SIZE_FAIL` относительно 10,000,000,000;
- target-only RSS на Agent1 CPU VM: около **11.13GB**, DFlash около **11.68GB**;
- real generation и mmproj smoke подтверждены Agent1 на real weights;
- strict greedy MTP/DFlash exactness: **FAIL**; speculative mode нельзя считать exact;
- RX570 не измерена; Windows instructions требуют запуска на пользовательской машине;
- original full-BF16 parity: **UNVERIFIED**;
- настоящий PR51 является evidence source; на этой VM полный download не повторялся из-за свободных ≈6GB.

## Файлы и pinned hashes

См. `research/phase13/integration/MANIFEST.json`. Основные компоненты:

- target shard1: 9,752,076,384 bytes, sha256 `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`;
- target PLE shard2: 11,520,258,240 bytes, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`;
- mmproj BF16: 902,822,144 bytes, sha256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`;
- DFlash2 Q4_K_M draft: 240,356,608 bytes, sha256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.

## Windows install

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Clean
```

`download.ps1` проверяет размер и SHA256 каждого файла. Для offline inference после проверенной загрузки сеть не нужна.

## Target-only API server — recommended correctness-first profile

Не использовать speculative draft для production correctness, пока exactness FAIL. Запуск target-only server:

```powershell
& <path-to>\llama-server.exe `
  -m "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" `
  --mmproj "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf" `
  -ngl 99 -cmoe -c 8192 -np 10 -cb `
  --host 127.0.0.1 --port 8080
```

OpenAI-compatible smoke:

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Answer only with the number: 2+2?\"}],\"max_tokens\":32,\"temperature\":0}'
```

Python smoke:

```python
import requests
r = requests.post("http://127.0.0.1:8080/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Answer only with the number: 2+2?"}],
    "max_tokens": 32,
    "temperature": 0,
}, timeout=60)
print(r.status_code, r.json()["choices"][0]["message"])
```

## Benchmark/parallel validation

Baseline/speculative benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File .\benchmark.ps1 `
  -TargetModel "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" `
  -DraftModel "$env:USERPROFILE\qwen4-boom-models\gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" `
  -Mmproj "$env:USERPROFILE\qwen4-boom-models\unsloth__Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf" `
  -ContextSize 8192 -Threads 6 -Runs 3 -MaxTokens 128 -DraftWidth 2
```

Для acceptance contract нужно отдельно измерить 1/2/4/8/10 simultaneous clients против serial outputs и записать `benchmark_runs.csv`, raw outputs, RAM/VRAM. На Agent4 T4 controlled surrogate continuous batching работал функционально, но exact serial/parallel совпадение при10 было только **6/10**; это не RX570 и не UD-IQ1 evidence, поэтому `PARALLEL10_PASS` пока **UNVERIFIED/FAIL** до пользовательского или эквивалентного test на actual Ready profile.
