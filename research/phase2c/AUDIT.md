# Phase 2C: аудит состояния и scope предыдущих выводов

## Состояние

- Базовая ветка: `devin/phase2b-functional-limits`, commit `39b8248cc8cef4fffac51e2722d8308183898406`.
- Новая ветка: `devin/phase2c-sensitivity-codec`.
- `main` не изменялся, merge не выполнялся.
- T4 доступна: Tesla T4, 15360 MiB, driver 580.196.07.
- В начале работы: около 20 GB свободного диска и 29 GiB available RAM на research VM.
- Существующие GGUF artifacts используются локально; модели не скачивались заново.
- Это не target environment Ryzen/RX570.

## Контроль бюджета

Phase 2C ограничен 60 минутами новых экспериментов. Начало записано в `results/phase2c/experiment_budget_start_epoch.txt`. Длительное обучение не запускалось.

## Точный scope выводов Phase 2B

Проверка исходников подтверждает следующие ограничения:

1. Joint coordinate refit в `phase2b_expert_functional.py` был только cheap coordinate correction поверх active neighbors. Это не полноценная совместная низкобитная квантизация и не доказательство невозможности всех cooperative codecs.
2. В раннем joint experiment было мало train tokens на большое число active experts; оценка статистически слабая и ill-conditioned. Поэтому вывод был negative/inconclusive, а не impossibility proof.
3. Math PPL probe в Phase 2B состоял из Wikipedia Linear algebra и Probability theory. Рост PPL не equivalent снижению accuracy решения математических задач.
4. Cache LP на 32/64 tokens чувствителен к cold start. 64-token check уменьшил miss traffic, но не изменил порядок величины.
5. Speculative traffic experiment использовал non-overlapping windows без cross-window cache retention. Он не был настоящим speculative decoding.
6. Качество оценивалось относительно IQ3_XXS core + BF16 PLE surrogate, не original BF16 model.
7. Layer-level pruning/top-k errors не включают downstream propagation и shared expert.

Эти ограничения не отменяют отрицательные результаты Phase 2B, но запрещают расширять их за пределы измеренного scope.

## Related sensitivity-aware quantization work

Проверены первичные страницы источников без переноса claims на Qwen4:

- QuIP# и AQLM показывают важность lattice/vector/codebook quantization и incoherence/sensitivity-aware objectives, но не доказывают качество для PLE Qwen4.
- TASA / *Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization*, arXiv:2607.00908, дата страницы 2026-07-01. Ключевое релевантное предупреждение authors: perplexity-based sensitivity может слабо correlated с reasoning sensitivity; task-only calibration может ухудшать robustness. Это прямо подтверждает необходимость domain-aware probes, но их результаты не reproduced здесь.
- MixQuant, arXiv:2607.23047, дата страницы 2026-07-25. Authors утверждают, что sensitivity layer зависит от bitwidth upstream layers и adaptive allocation важнее fixed single-budget allocation. Для нашего row/group PLE случая это означает, что независимые importance scores могут быть недостаточны.
- Embedding-specific quantization нельзя автоматически переносить на PLE: PLE не обычный token embedding, а input в nonlinear key/query/gated value/conv pathway в layer 1.

## Реальная архитектура PLE

Проверен `llama.cpp/src/models/qwen4exp.cpp`:

- PLE используется только в layer 1 для этой конфигурации;
- 16 rows ×128 components объединяются в embedding dimension 2048;
- `ple_key` создаёт key dimension 8192, `ple_value` — value dimension 2048;
- key проходит grouped RMS norm;
- gate является sigmoid signed-square-root функцией от per-stream dot(key, query);
- value умножается на gate;
- далее есть grouped norm, depthwise causal conv, SiLU и residual addition.

Следовательно простая projection energy `W^T W` является surrogate sensitivity approximation, а не полным downstream Jacobian. Именно так она маркируется во всех Phase 2C результатах.

## Локальная инструментация llama.cpp

Для token-level evidence локально patched `tools/perplexity/perplexity.cpp`:

- `KLD_TOKEN_DUMP_PATH` записывает per-position KL и Δp;
- `MC_DUMP_PATH` был добавлен для multiple-choice logprobs, но built-in multiple-choice несовместим с текущим PLE implementation because common-prefix tokens shared across sequences trigger `PLE n-gram embeddings do not support tokens shared by multiple sequences`.

Эти патчи являются local research instrumentation и не предназначены для upstream llama.cpp.
