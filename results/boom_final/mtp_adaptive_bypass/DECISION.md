# DECISION: causal adaptive MTP bypass prototype

## Статус

**INCONCLUSIVE_COMPILE_ONLY_PATCH + MEASURED_NEGATIVE_UPPER_BOUND**. Реализован default-off causal bypass prototype, но локально нет reduced-vocab draft checkpoint, поэтому новый matched no-spec/MTP experiment не выполнен и никакого speed claim нет. Существующие coordinator measurements показывают, что даже perfect prompt-level oracle bypass дал бы только малое улучшение, не order-of-magnitude.

## Почему unconditional MTP rejected

По уже измеренным exact lazyfixedsplit runs на cloud CPU:

| draft/config | mean MTP/base | perfect prompt oracle mean |
|---|---:|---:|
| rv64 nmax2 | 1.0398 | 1.1012 |
| rv64 nmax3 | 1.0296 | 1.1131 |
| rv64europlus nmax1 | 1.0226 | 1.0428 |
| rv64europlus nmax2 | 1.0190 | 1.0500 |
| rv64europlus nmax3 | **0.9908** | 1.0441 |

Промпт 2 стабильно хуже baseline (например rv64 nmax3 ratio 0.749), поэтому bypass нужен. Но даже идеальное знание будущего prompt label поднимает mean лишь примерно до 1.04–1.11 на этом small CPU diagnostic; это не path к strict 100 tok/s. Подробности: `oracle_analysis.json` sha256 `8204cd92d449830f557ab7aff08abf16387800dd4510b8b3e58c3640ba1748e2`.

## Patch

- Patch: `runtime/boom_final/patches/llama-server-spec-adaptive-bypass.patch`
- sha256: `48abb7858ec305d5a814d20489f076876a0d4987bedb8adeac5ba3089997e3f9`
- forward dry-run: PASS; patched output byte-identical reference copy; reverse dry-run: PASS.
- Compiled `llama-server` sha256: `3216bf5564ea1bc8565d5de5a0d590e5cf3d1fff37d768a0368d16f8a62d5fa4`
- Compiled `libllama-server-impl.so` sha256: `785157a725c5ea1829b3af0b0337896e9cdeb060f90a82b613ee9b52b60e49fa`
- Compile target `llama-server`: PASS. Runtime behavior не проверен из-за отсутствия draft model.

## Algorithm

Флаг default OFF: `LLAMA_SERVER_SPEC_ADAPTIVE_BYPASS=1`.

Для каждого verification scan используются только прошлые causal observations:

```text
benefit = 1 + accepted_draft_tokens - estimated_verification_cost(n_draft)
```

Diagnostic cost ratios для exact small-batch CPU verification hardcoded как первый prototype:

```text
n_draft 0/1/2/3 -> 1.0/1.6/2.0/2.2; далее +0.15 за draft token
```

Последние 8 verification scans суммируются в sliding window. Если суммарный benefit < 0, сервер приостанавливает drafting на 8 decode steps, затем делает probe scan и обновляет то же causal window. Решение не использует future tokens, prompt language label или offline oracle.

## Evidence за cost model

Существующие measured rows дают независимое подтверждение, что verification cost ratio растёт примерно как batch cost:

- rv64 nmax3: scan cost ratios 2.12/2.10/1.94, mean output/scan 2.41/2.60/1.48; ratios speed almost exactly follow output/cost.
- rv64europlus nmax1: scan cost ratios 1.57/1.60/1.62, mean output/scan 1.71/1.71/1.55.
- Поэтому acceptance-only без cost недостаточен; draft length 3 с acceptance может быть хуже baseline, если batch verification стоит ~2x.

## Required matched validation

На машине с verified draft выполнить одинаковые prompts/checkpoint/binary controls три режима:

```bash
# matched no-spec baseline: speculation off
# unconditional spec baseline: LLAMA_SERVER_SPEC_ADAPTIVE_BYPASS unset
# causal bypass: LLAMA_SERVER_SPEC_ADAPTIVE_BYPASS=1
```

Нужно записать per-prompt exact token IDs, output hashes, draft accepted/generated, target decode scans, predicted ms/tok, end-to-end wall, binary/model/draft hashes и env. Acceptance criterion: exactness unchanged; bypass never slower than matched no-spec beyond noise; aggregate speedup must exceed unconditional MTP and preferably oracle-analysis lower expectation. Если bypass не воспроизводимо улучшает prompt-2 regression без потери prompt-0/1 gains — negative result, flag остаётся OFF.

## Ограничения

- Нет локального файла `qwen4-mtp-rv64k-q2k-outiq1-embq2k-draft.gguf`; не скачивался и неfabricate результат.
- Cost constants получены из cloud CPU exact-config evidence, не RX570/Vulkan. Для target нужен отдельный calibration или online measured cost.
- Draft generation cost явно не моделируется; measured reduced-vocab draft overhead в existing rows выглядит маленьким (~1–2% residual), но это не доказано для всех конфигураций.
- Sliding window/probe параметры 8 не оптимизированы; blind tuning запрещён. Нужен measured 9x256 multilingual matrix.
- Patch не включается по умолчанию и не является release acceleration.

## Решение

**Передать coordinator как compile-validated experimental patch, не включать default.** Главный вывод уже сейчас: adaptive bypass — защита от regression с малым верхним выигрышем, а не order-of-magnitude breakthrough. Основной runtime priority остаётся снижение unique expert bytes/verification cost и direct packed execution efficiency.
