# EVAL_PROTOCOL — Qwen4-Boom FINAL

Статусы обязательны: MEASURED / PROJECTED / PUBLISHER / BLOCKED / UNVERIFIED / INCONCLUSIVE.

## Принципы

1. Все сравнения только после фиксации artifact+runtime SHA. Никакой подстройки по closed test.
2. Одинаковые prompt set, sampling, max_tokens, context, reasoning mode, warm/cold правила для original/base/competitor/candidate.
3. Rejected speculative draft tokens не считаются output. В скорость включаются только accepted output tokens; draft counters отдельно.
4. T4/CUDA, Linux CPU, Windows/RX570/Vulkan результаты не смешивать. Каждая строка матрицы содержит hardware/backend/flags.
5. Publisher claims нельзя использовать как locally reproduced evidence.

## Минимальные наборы

- Smoke: text EN, code Python, math, RU, PL, tool-call shaped prompt, synthetic image. Это не quality benchmark.
- Dev quality: независимые prompts по доменам, paired outputs против exact BF16 original где feasible; uncertainty по paired bootstrap/CI.
- Vision: ChartQA/DocVQA/TextVQA или воспроизводимый bounded subset с exact scoring; synthetic smoke только load/function evidence.
- Long context: needle/variable tracking 32K/64K/128K, затем 1M только если память/время реально позволяют и retention доказан.
- Parallel: barrier-launched 1/2/4/8/10 independent requests, active slots evidence, sentinels, 3 repetitions, per-request and aggregate accepted tok/s, TTFT/p50/p95.
- Resources: RAM/VRAM/CPU/SSD joint profile under same run, не separate convenience samples.

## Текущее состояние

Локально выполнены только smoke и CUDA preflight/initial CUDA smoke. Quality parity, original BF16 comparison, strict resource gates и competitor Pareto пока UNVERIFIED.
